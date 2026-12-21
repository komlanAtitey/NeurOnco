#!/usr/bin/env python3
"""Manuscript figures for the bulk-transcriptomic phase, with source data.

Produces Figures 2-5 as vector PDF plus a PNG proof at 300 dpi, sized to
Nature Methods column widths (89 mm single, 183 mm double), and writes the
numbers behind every panel to figures/source_data/.

REPRODUCIBILITY CONTRACT. Each panel assembles a tidy DataFrame, hands it to
the recorder, and then draws FROM THE RECORDED FRAME. Nothing is plotted that
was not exported and nothing is exported that was not plotted, so the source
data cannot drift from the figure. The recorder also writes:

    source_data/<panel>.csv          one tidy table per panel
    source_data/source_data.xlsx     the same tables, one sheet per panel
                                     (written only if openpyxl is installed)
    source_data/MANIFEST.json        provenance for the whole run
    source_data/INDEX.csv            panel -> file -> origin, for the reader

MANIFEST.json records this script's md5, the seed, the md5 and row count of
every input file read, library versions, the host and the UTC timestamp, and
for each panel whether its numbers came from a committed CSV or from the
CONSTANTS block below.

TWO SOURCES OF NUMBERS, AND THE DIFFERENCE MATTERS.

  1. Panels built from committed CSVs. Figure 4 reads results/per_gene/*.csv
     written by per_gene_breakdown.py and replication_check.py. Nothing is
     recomputed and nothing is hard-coded; change the analysis and the figure
     follows. These panels are marked origin=csv in the manifest.

  2. Panels built from the CONSTANTS block below. Figures 2, 3 and 5 draw on
     results/stage1_v2, results/f1f2 and results/depth_asymmetry_matched,
     whose column layouts are not assumed here. Their values are transcribed
     from the project record, each with its source named in a comment, and
     are marked origin=constants in the manifest.
     **Check these against the result files before submission** and, better,
     replace each block with a read of its own CSV once the layout is fixed.

Standard errors for the per-cohort forest panels are derived as |effect / z|,
which is the definition of z under the competitive null, not an estimate. The
derived se and the interval bounds are exported alongside the inputs so the
derivation is checkable.

    python make_figures.py --results results --out figures
    python make_figures.py --results results --out figures --figures 4
    python make_figures.py --results results --out figures --no-source-data
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402

# --------------------------------------------------------------------------
# Palette. Okabe-Ito subset, validated: worst adjacent pair dE 11.0 (deutan),
# 24.2 (normal vision). Colour never carries identity alone -- every series
# is also directly labelled. GREEN is reserved for controls.
# --------------------------------------------------------------------------
BLUE = "#0072B2"      # adenocarcinoma; negative effect
VERM = "#D55E00"      # squamous; positive effect
GREEN = "#009E73"     # controls only
ORANGE = "#E69F00"    # reference lines, always with a text label
INK = "#1a1a1a"
MUTED = "#6b6b6b"
FAINT = "#d9d9d9"
HIST = {"LUAD": BLUE, "LUSC": VERM}
HIST_LABEL = {"LUAD": "Adenocarcinoma", "LUSC": "Squamous"}

MM = 1.0 / 25.4
W1, W2 = 89 * MM, 183 * MM           # Nature Methods column widths

PC_PREFIX = "positive_control"
# Run of record. Figure 2a reads its combined (se_total) errors here.
STEP1_DIR = "stage1_v3_precise"

# Which points carry a name in Figure 4c, and where the name sits relative to
# the point. A gene appearing in two series is labelled once only, so the
# bottom-left cluster does not collapse into overlapping text.
LABEL_POINTS = {
    ("LUSC", "NRP_neurotrophic"): {"ARTN": (-6, 6), "GDNF": (4, -8),
                                   "NGF": (5, -2)},
    ("LUAD", "NRP_receptor"): {"GRIA1": (7, -1), "ADRB1": (8, 3),
                               "ADRB2": (4, -9)},
    ("LUSC", "NRP_receptor"): {},
}

# ==========================================================================
# CONSTANTS -- transcribed from the project record. Verify before submission.
# Every block names the document it came from; the manifest records that name.
# ==========================================================================

CONST_SOURCES = {
    "NEURO": "results/stage1_v3_precise (n_null 2000, obs_draws 1000, "
             "obs_reps 20, null_draws 50) — run of record from 2026-11-18",
    "NEURO_POOLED": "step1-result-histology.md S2",
    "SPEC_GRID": "step1-result-histology.md S7",
    "POWER": "step1-revised.md, realised power",
    "FAMILIES": "step1-result-histology.md S7; PROJECT-REFERENCE.md S1",
    "AXON": "step1-result-histology.md S7",
    "CONTROLS": "step1-result-histology.md S1; d5-qc-decision.md",
    "ISCHAEMIA": "f1f2-ischemia-result.md",
    "DEPTH": "luca-depth-confound.md; luca-matched-result.md",
}

# SUPERSEDED as the panel's source: figure2() now reads these from
# stage1/per_cohort.csv (see _neuro_from_runs). Kept per Governance 8.
NEURO_PUBLISHED = [
    # cohort,        histology, effect,  z,     pairs
    ("TCGA-LUAD",    "LUAD",    +0.0128, +0.06,  58),
    ("CPTAC-LUAD",   "LUAD",    +0.0117, +0.07, 215),
    ("TCGA-LUSC",    "LUSC",    +0.6060, +1.95,  51),
    ("CPTAC-LSCC",   "LUSC",    +0.4725, +2.04,  96),
]
# Pooled on se_total (patient-level sampling error combined with Monte
# Carlo error), which is why these intervals are far tighter than the
# sigma_null ones they replace. LUSC is I2 = 82% and must not be quoted
# unqualified; it is drawn with a heterogeneity mark.
# NOT DERIVABLE, and deliberately so. Pooled fixed-effect estimates with I2.
# No stage computes them and no result file holds them. Pooling here would put
# the project's central histology comparison inside a figure script, where it
# would be invisible to the dominance audit, to C13's independence constraints
# and to the I2 = 82% qualification that B10 rests on. VERIFY BY HAND.
NEURO_POOLED = {                       # effect, ci_lo, ci_hi, I2
    "LUAD": (+0.0118, -0.013, +0.036, 0),
    "LUSC": (+0.5229, +0.468, +0.577, 82),
}
# Sign-flip counts were substantially Monte Carlo noise (CPTAC-LUAD fell
# from 23 to 1 once obs_draws rose). The z RANGE is the stable statistic
# and is what the panel reports.
# PARTLY SUPERSEDED: the z RANGE is now read from stage1/sensitivity.csv.
# The sign-flip counts are NOT derived -- C14 records them as substantially
# Monte Carlo noise (CPTAC-LUAD fell from 23 to 1 once obs_draws rose) and
# names the z range as the stable statistic the panel reports. Recomputing a
# "flip" would require choosing a reference sign here, which is an analytical
# decision and not a figure-script one.
SPEC_GRID_PUBLISHED = {                # zmin, zmax, flips A, flips B, n
    "LUAD": (-0.20, +0.23, 13, 1, 27),
    "LUSC": (+1.67, +2.33, 0, 0, 27),
}
POWER = {"n_pairs": 273, "mde_80": 0.287, "power_at_g30": 0.835, "alpha": 0.05}
# NOT DERIVABLE -- same reason as NEURO_POOLED. Also carries the
# histology-difference p that figure3b's caption quotes. VERIFY BY HAND.
FAMILIES = [
    # family,               LUAD pooled, LUSC pooled, histology-difference p
    ("NRP_neurotrophic",    +0.0118,     +0.5229,     0.0253),
    ("NRP_axon_guidance",   -1.0303,     -0.9943,     0.9607),
    ("NRP_receptor",        -0.7190,     -0.3779,     0.1057),
]
# Per-cohort axon-guidance effects. z values are NOT in the project record --
# see Known gaps in the manuscript. Effects only, so no interval is drawn.
# SUPERSEDED as the panel's source: figure3() now reads these from
# stage1/per_cohort.csv (see _axon_from_runs). Kept per Governance 8.
# The old comment above claimed "z values are NOT in the project record" --
# that is no longer true. The run of record carries them: -4.5959, -4.9903,
# -3.5743, -3.5406. A declared manuscript gap closed by the verified run.
AXON_PUBLISHED = [("TCGA-LUAD", "LUAD", -1.0613), ("CPTAC-LUAD", "LUAD", -1.0236),
                  ("TCGA-LUSC", "LUSC", -1.1218), ("CPTAC-LSCC", "LUSC", -0.9577)]
# SUPERSEDED as the panel's source: figure5() now reads these from the run
# outputs (see _controls_from_runs below). Kept, not deleted, because these are
# the values the published figure showed and Governance 8 requires the original
# outputs stay identifiable. Verified 2026-11-24 against the run of record and
# the matched LuCA runs -- all six rows agree to two decimals; the LuCA negative
# control is D5_pancreatic_acinar per deviation D-5, the bulk rows olfactory.
CONTROLS_PUBLISHED = [
    # analysis,                 positive z, negative z
    ("TCGA-LUAD",               +8.79, +0.07),
    ("CPTAC-LUAD",              +7.59, -1.96),
    ("TCGA-LUSC",               +9.11, +1.62),
    ("CPTAC-LSCC",              +8.48, +0.29),
    ("LuCA-LUAD-epithelial",    +3.20, -1.39),
    ("LuCA-LUAD-all",           +2.90, -0.69),
]
# SUPERSEDED as the panel's source: figure5() now reads these from
# ischemia/f2_ischemia.csv. Kept per Governance 8. Verified 2026-11-24 --
# all twelve numbers and all six verdicts agree.
ISCHAEMIA_PUBLISHED = [
    # module,              rho,    adjusted beta, verdict
    ("NRP_neurotrophic",   -0.068, -0.097, "PASS"),
    ("NRP_axon_guidance",  +0.481, +0.449, "FAIL"),
    ("NRP_receptor",       +0.502, +0.367, "FAIL"),
    ("humoral_cachexia",   +0.274, +0.323, "PASS"),
    ("proliferation",      -0.355, -0.248, "FAIL"),
    ("olfactory",          -0.238, -0.166, "PASS"),
]
# NOT DERIVABLE: no stage produces this. From luca-depth-confound.md.
# VERIFY BY HAND.
DEPTH = {"before": (-0.406, 0.039), "after": (+0.147, 0.473)}


# --------------------------------------------------------------------------
# Source-data recorder
# --------------------------------------------------------------------------
def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SourceData(object):
    """Collects the frame behind every panel and writes it out.

    Panels call record(); the frame that comes back is the frame they plot,
    which is what keeps the export and the figure identical.
    """

    def __init__(self, out: Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self.dir = out / "source_data"
        self.entries = []
        self.inputs = []
        self.frames = {}
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def record(self, panel: str, df: pd.DataFrame, origin: str,
               source: str, note: str = "") -> pd.DataFrame:
        if not self.enabled:
            return df
        path = self.dir / (panel + ".csv")
        # %.6g keeps every reported digit without exporting binary noise
        # such as -0.40800000000000003 from an exact arithmetic step.
        df.to_csv(path, index=False, float_format="%.6g")
        self.frames[panel] = df
        self.entries.append({
            "panel": panel,
            "file": path.name,
            "rows": int(len(df)),
            "columns": list(df.columns),
            "origin": origin,              # "csv" or "constants"
            "source": source,
            "note": note,
        })
        return df

    def note_input(self, path: Path, rows: int = -1) -> None:
        if not self.enabled or not path.exists():
            return
        self.inputs.append({
            "path": str(path),
            "md5": md5_file(path),
            "bytes": path.stat().st_size,
            "rows": int(rows) if rows >= 0 else None,
        })

    def finish(self, script: Path, seed: int) -> None:
        if not self.enabled or not self.entries:
            return
        index = pd.DataFrame([
            {"panel": e["panel"], "file": e["file"], "rows": e["rows"],
             "origin": e["origin"], "source": e["source"], "note": e["note"]}
            for e in self.entries])
        index.to_csv(self.dir / "INDEX.csv", index=False)

        try:
            user = getpass.getuser()
        except Exception:
            user = None
        manifest = {
            "generated_utc": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
            "script": {"path": str(script), "md5": md5_file(script)},
            "seed": seed,
            "command": " ".join(sys.argv),
            "environment": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__,
                "platform": platform.platform(),
                "host": socket.gethostname(),
                "user": user,
            },
            "inputs": self.inputs,
            "panels": self.entries,
            "constants_sources": CONST_SOURCES,
            "caveat": ("Panels with origin=constants were transcribed from "
                       "the project record and must be checked against the "
                       "result files before submission."),
        }
        with open(self.dir / "MANIFEST.json", "w") as fh:
            json.dump(manifest, fh, indent=2)

        try:
            with pd.ExcelWriter(self.dir / "source_data.xlsx") as xl:
                index.to_excel(xl, sheet_name="INDEX", index=False)
                for panel, df in self.frames.items():
                    df.to_excel(xl, sheet_name=panel[:31], index=False)
        except Exception as exc:                        # openpyxl missing
            print("  (no xlsx workbook: " + str(exc) + ")")

        n_const = sum(1 for e in self.entries if e["origin"] == "constants")
        print("\nSource data -> " + str(self.dir))
        print("  " + str(len(self.entries)) + " panel tables, "
              + str(len(self.inputs)) + " input files fingerprinted, "
              + str(n_const) + " panels from CONSTANTS")


# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------
def set_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.edgecolor": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,     # editable text in Illustrator, not outlines
        "ps.fonttype": 42,
    })


def panel(ax, letter: str, dx: float = -0.11, dy: float = 1.06) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="top", ha="left", color=INK)


def zero_line(ax, vertical: bool = True) -> None:
    if vertical:
        ax.axvline(0.0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
    else:
        ax.axhline(0.0, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / (name + "." + ext))
    plt.close(fig)
    print("  wrote " + str(out / (name + ".pdf")) + " and .png")


# --------------------------------------------------------------------------
# Figure 2 -- the primary negative
# --------------------------------------------------------------------------
def _patient_ses(results: Path, module: str = "NRP_neurotrophic"):
    """Patient-level sampling SEs from a Step 1 run, if one is available.

    The competitive sigma_null is NOT a sampling standard error, so an
    interval built from it is an acceptance region and not a confidence
    interval. Where `per_cohort.csv` carries `se_patient` (written by
    stage1_histology.py from 2026-11-18) the figure uses it and the panel
    is a genuine CI. Without it the panel falls back to the null scale and
    says so on the axis.
    """
    # STEP1_DIR names the ARCHIVED run directory ("stage1_v3_precise"); the
    # unified pipeline writes the same file to "stage1". Try both.
    #
    # Without the fallback this returned None and figure2a silently drew the
    # matched-null scale instead -- an acceptance region roughly 6x wider than
    # the patient-level interval (TCGA-LUAD: 0.20476 against se_total
    # 0.035205). Nothing false was published, because se_kind records which
    # scale was used, but the panel understated the precision of the very null
    # it exists to demonstrate.
    path = results / STEP1_DIR / "per_cohort.csv"
    if not path.exists():
        alt = results / "stage1" / "per_cohort.csv"
        if not alt.exists():
            return None, path, None
        path = alt
    d = pd.read_csv(path)
    if "module" not in d.columns:
        return None, path, None
    # C17 keeps se_patient, se_competitive and the binomial SE distinct, and
    # C14 records se_total as a LOWER BOUND (it omits the Monte Carlo error of
    # the null quantiles). Whichever is used must be named, not reported as
    # "patient-level" generically.
    col = ("se_total" if ("se_total" in d.columns
                          and d.se_total.notna().all()) else "se_patient")
    if col not in d.columns:
        return None, path, None
    d = d[d.module == module]
    return ({str(r.project): float(getattr(r, col)) for r in d.itertuples()}
            or None), path, col


_NEURO_COHORTS = ["TCGA-LUAD", "CPTAC-LUAD", "TCGA-LUSC", "CPTAC-LSCC"]


def _neuro_from_runs(results: Path):
    """NRP_neurotrophic per cohort -- (cohort, histology, effect, z, n_pairs).

    Same shape as NEURO_PUBLISHED so the drawing code is untouched.
    """
    path = results / "stage1" / "per_cohort.csv"
    if not path.is_file():
        raise SystemExit(f"figure2a: {path} missing -- run stage1.")
    d = pd.read_csv(path)
    out = []
    for c in _NEURO_COHORTS:
        hit = d[(d["project"].astype(str) == c)
                & (d["module"].astype(str) == "NRP_neurotrophic")]
        if len(hit) != 1:
            raise SystemExit(
                f"figure2a: expected 1 NRP_neurotrophic row for {c} in "
                f"{path}, found {len(hit)}. Do not plot from constants.")
        r = hit.iloc[0]
        out.append((c, str(r["histology"]), float(r["effect"]),
                    float(r["z"]), int(r["n_pairs"])))

    pub = {n: (e, z) for n, _, e, z, _ in NEURO_PUBLISHED}
    for n, _, e, z, _ in out:
        pe, pz = pub[n]
        if abs(pe - e) > 0.00005 or abs(pz - z) > 0.0005:
            print(f"  figure2a: DIFFERS FROM PUBLISHED for {n}: "
                  f"published {pe:+.4f}/{pz:+.3f}  derived {e:+.4f}/{z:+.3f}")
    return out, str(path)


def _spec_range_from_runs(results: Path):
    """Per-histology z range over the specification grid, plus its size.

    Returns {histology: (z_min, z_max, n_specifications)}. Sign-flip counts
    are NOT derived here -- see SPEC_GRID_PUBLISHED.
    """
    path = results / "stage1" / "sensitivity.csv"
    if not path.is_file():
        raise SystemExit(f"figure2b: {path} missing -- run stage1.")
    d = pd.read_csv(path)
    d = d[d["module"].astype(str) == "NRP_neurotrophic"]
    if d.empty:
        raise SystemExit(
            f"figure2b: no NRP_neurotrophic rows in {path}. The grid is the "
            f"panel's subject; do not fall back to constants.")
    out = {}
    for hist, g in d.groupby(d["histology"].astype(str)):
        n_spec = g.groupby(["normalization", "n_bins",
                            "detection_filter"]).ngroups
        out[hist] = (float(g["z"].min()), float(g["z"].max()), int(n_spec))
    for hist, (lo, hi, n) in out.items():
        if hist in SPEC_GRID_PUBLISHED:
            plo, phi, _, _, pn = SPEC_GRID_PUBLISHED[hist]
            if abs(plo - lo) > 0.005 or abs(phi - hi) > 0.005 or pn != n:
                print(f"  figure2b: DIFFERS FROM PUBLISHED for {hist}: "
                      f"published {plo:+.2f}..{phi:+.2f} n={pn}  derived "
                      f"{lo:+.2f}..{hi:+.2f} n={n}")
    return out, str(path)


def figure2(results: Path, out: Path, sd: SourceData) -> None:
    # ---- data ----------------------------------------------------------
    ses, se_path, _se_col = _patient_ses(results)
    if ses is not None:
        sd.note_input(se_path)
        print(f"  figure 2a: {_se_col} from {se_path}")
    else:
        print("  figure 2a: no se_patient found; intervals are on the "
              "null scale and are labelled as such")
    _neuro, _neuro_path = _neuro_from_runs(results)
    _spec, _spec_path = _spec_range_from_runs(results)
    rows = []
    for hist in ("LUAD", "LUSC"):
        for name, h, eff, z, n in _neuro:
            if h != hist:
                continue
            se_null = abs(eff / z) if z != 0 else float("nan")
            se = (ses.get(name, se_null) if ses is not None else se_null)
            rows.append({"row_type": "cohort", "cohort": name,
                         "histology": hist, "n_pairs": n, "effect": eff,
                         "z": z, "se_null": se_null, "se_used": se,
                         "I2": np.nan,
                         "se_kind": (_se_col if ses is not None
                                     else "matched_null"),
                         "ci_lo": eff - 1.96 * se, "ci_hi": eff + 1.96 * se})
        m, lo, hi, i2 = NEURO_POOLED[hist]
        rows.append({"row_type": "pooled", "cohort": HIST_LABEL[hist],
                     "I2": i2,
                     "histology": hist,
                     "n_pairs": sum(n for _, h, _, _, n in _neuro if h == hist),
                     "effect": m, "z": np.nan, "se_null": np.nan,
                     "se_used": np.nan, "se_kind": "pooled_se_total",
                     "ci_lo": lo, "ci_hi": hi})
    d2a = sd.record(
        "figure2_a", pd.DataFrame(rows), "csv",
        _neuro_path + "; pooled rows: " + CONST_SOURCES["NEURO_POOLED"]
        + " (transcribed -- no stage computes them)",
        "se_used is the patient-level sampling error where a Step 1 run "
        "supplies it, otherwise the matched-null scale |effect / z|, which "
        "is an acceptance region and NOT a confidence interval. se_kind "
        "records which. Pooled rows carry the reported interval.")

    d2b = sd.record("figure2_b", pd.DataFrame([
        {"histology": h, "z_min": _spec[h][0], "z_max": _spec[h][1],
         "sign_flips_cohort1": SPEC_GRID_PUBLISHED[h][2],
         "sign_flips_cohort2": SPEC_GRID_PUBLISHED[h][3],
         "n_specifications": _spec[h][2]}
        for h in SPEC_GRID_PUBLISHED]), "csv",
        _spec_path + "; sign-flip counts transcribed from "
        + CONST_SOURCES["SPEC_GRID"],
        "z range and specification count derived from the grid; the range is "
        "drawn as a span. Sign-flip counts are transcribed, not derived: "
        "C14 records them as substantially Monte Carlo noise and names the z "
        "range as the stable statistic.")

    g = np.linspace(0.0, 0.6, 200)
    zc = st.norm.ppf(1.0 - POWER["alpha"] / 2.0)
    ncp = g * np.sqrt(float(POWER["n_pairs"]))
    d2c = sd.record("figure2_c_curve", pd.DataFrame(
        {"g": g, "power": st.norm.sf(zc - ncp) + st.norm.cdf(-zc - ncp)}),
        "constants", CONST_SOURCES["POWER"],
        "Two-sided normal approximation at n = " + str(POWER["n_pairs"])
        + ", alpha = " + str(POWER["alpha"]) + "; computed in this script.")
    d2cm = sd.record("figure2_c_markers", pd.DataFrame([
        {"label": "MDE at 80% power", "g": POWER["mde_80"], "power": 0.80},
        {"label": "power at g = 0.30", "g": 0.30,
         "power": POWER["power_at_g30"]}]), "constants",
        CONST_SOURCES["POWER"], "Reported values, not re-derived.")

    # ---- draw ----------------------------------------------------------
    fig = plt.figure(figsize=(W2, 1.55 * W1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0],
                          hspace=0.46, wspace=0.40)

    ax = fig.add_subplot(gs[0, :])
    y, ticks, labels = 0.0, [], []
    for hist in ("LUAD", "LUSC"):
        sub = d2a[(d2a.histology == hist) & (d2a.row_type == "cohort")]
        for r in sub.itertuples():
            ax.plot([r.ci_lo, r.ci_hi], [y, y], color=HIST[hist], lw=1.1,
                    solid_capstyle="butt", zorder=2)
            ax.plot([r.effect], [y], "o", ms=3.4, color=HIST[hist],
                    mec="white", mew=0.6, zorder=4)
            ticks.append(y)
            labels.append(r.cohort + "  (n = " + str(int(r.n_pairs)) + ")")
            y -= 1.0
        p = d2a[(d2a.histology == hist) & (d2a.row_type == "pooled")].iloc[0]
        ax.plot([p.ci_lo, p.effect, p.ci_hi, p.effect, p.ci_lo],
                [y, y + 0.26, y, y - 0.26, y], color=HIST[hist], lw=0.8,
                zorder=3)
        ax.fill([p.ci_lo, p.effect, p.ci_hi, p.effect],
                [y, y + 0.26, y, y - 0.26], color=HIST[hist], alpha=0.85,
                zorder=3)
        i2 = int(NEURO_POOLED[hist][3])
        ax.text(p.ci_hi + 0.04, y, "I² = " + str(i2) + "%"
                + ("  — not pooled in text" if i2 >= 50 else ""),
                fontsize=6, color=(VERM if i2 >= 50 else MUTED),
                va="center", ha="left")
        ticks.append(y)
        labels.append(HIST_LABEL[hist] + " pooled")
        y -= 1.6
    zero_line(ax)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Competitive effect, tumour − adjacent normal "
                  + ("(95% CI, patient-level)" if ses is not None
                     else "(bars: matched-null scale, not a CI)"))
    ax.set_ylim(y + 0.9, 0.8)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Line2D([], [], color=HIST[h], lw=1.1, marker="o",
                              ms=3.4, mec="white", mew=0.6,
                              label=HIST_LABEL[h])
                       for h in ("LUAD", "LUSC")],
              loc="lower left", handlelength=1.4)
    panel(ax, "a", dx=-0.17)

    ax = fig.add_subplot(gs[1, 0])
    for i, r in enumerate(d2b.itertuples()):
        col = HIST[r.histology]
        ax.plot([i, i], [r.z_min, r.z_max], color=col, lw=4.5, alpha=0.30,
                solid_capstyle="round", zorder=1)
        ax.plot([i, i], [r.z_min, r.z_max], color=col, lw=1.0, zorder=2)
        for v in (r.z_min, r.z_max):
            ax.plot([i], [v], "o", ms=3.4, color=col, mec="white", mew=0.6,
                    zorder=3)
        ax.text(i, r.z_max + 0.22,
                ("%+.2f to %+.2f" % (r.z_min, r.z_max))
                + "\nacross " + str(int(r.n_specifications)) + " specs",
                ha="center", va="bottom", fontsize=6, color=INK)
    ax.axhspan(-1.96, 1.96, color=FAINT, alpha=0.45, zorder=0, lw=0)
    ax.text(-0.50, -1.22, "not significant", fontsize=6, color=MUTED,
            va="center", ha="left")
    zero_line(ax, vertical=False)
    ax.set_xticks(list(range(len(d2b))))
    ax.set_xticklabels([HIST_LABEL[h] for h in d2b.histology])
    ax.set_xlim(-0.55, len(d2b) - 0.45)
    ax.set_ylim(-1.4, 3.4)
    ax.set_ylabel("Competitive z across 27 specifications")
    panel(ax, "b", dx=-0.32)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(d2c.g, d2c.power, color=BLUE, lw=1.4, zorder=3)
    ax.axhline(0.80, color=ORANGE, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.text(0.595, 0.815, "80% power", fontsize=6, color=ORANGE, ha="right")
    for i, r in enumerate(d2cm.itertuples()):
        col = ORANGE if i == 0 else GREEN
        ax.plot([r.g], [r.power], "o", ms=4.0, color=col, mec="white",
                mew=0.6, zorder=4)
        txt = ("MDE " + ("%.3f" % r.g)) if i == 0 \
            else (("%.1f%%" % (100.0 * r.power)) + " at g = 0.30")
        ax.annotate(txt, xy=(r.g, r.power), xytext=(0.355, 0.50 - 0.17 * i),
                    fontsize=6, color=INK,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
    ax.set_xlabel("True effect, Hedges' g")
    ax.set_ylabel("Power, adenocarcinoma ("
                  + str(POWER["n_pairs"]) + " pairs)")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 0.6)
    panel(ax, "c", dx=-0.30)

    save(fig, out, "figure2_primary_null")


# --------------------------------------------------------------------------
# Figure 3 -- three families
# --------------------------------------------------------------------------
def _axon_from_runs(results: Path):
    """Per-cohort NRP_axon_guidance rows, read from the run of record.

    Returns effect AND z. The published panel drew effects only, on the stated
    grounds that z was unavailable; it is available now, so the panel could
    carry intervals. Drawing them is a change to a published figure and is NOT
    done here -- the data is supplied and the drawing left alone.
    """
    path = results / "stage1" / "per_cohort.csv"
    if not path.is_file():
        raise SystemExit(f"figure3b: {path} missing -- run stage1.")
    d = pd.read_csv(path)
    rows = []
    for c in ["TCGA-LUAD", "CPTAC-LUAD", "TCGA-LUSC", "CPTAC-LSCC"]:
        hit = d[(d["project"].astype(str) == c)
                & (d["module"].astype(str) == "NRP_axon_guidance")]
        if len(hit) != 1:
            raise SystemExit(
                f"figure3b: expected 1 NRP_axon_guidance row for {c} in "
                f"{path}, found {len(hit)}. Do not plot from constants.")
        r = hit.iloc[0]
        rows.append({"cohort": c, "histology": str(r["histology"]),
                     "effect": float(r["effect"]), "z": float(r["z"])})
    df = pd.DataFrame(rows)

    # Any divergence from the published values is a finding, not a merge
    # conflict: say so rather than overwrite quietly.
    pub = {c: e for c, _, e in AXON_PUBLISHED}
    drift = [(r.cohort, pub[r.cohort], r.effect) for r in df.itertuples()
             if abs(pub[r.cohort] - r.effect) > 0.00005]
    if drift:
        print("  figure3b: DERIVED VALUES DIFFER FROM PUBLISHED:")
        for c, a, b in drift:
            print(f"    {c}: published {a:+.4f}  derived {b:+.4f}")
    return df, str(path)


def figure3(results: Path, out: Path, sd: SourceData) -> None:
    d3a = sd.record("figure3_a", pd.DataFrame([
        {"family": f, "effect_LUAD": a, "effect_LUSC": b,
         "histology_difference_p": p} for f, a, b, p in FAMILIES]),
        "constants", CONST_SOURCES["FAMILIES"],
        "Pooled fixed-effect estimates by histology.")
    _axon, _axon_path = _axon_from_runs(results)
    d3b = sd.record("figure3_b", _axon, "csv", _axon_path,
        "Per-cohort NRP_axon_guidance effects, with z, from the run of record. "
        "The panel draws effects only; z is recorded here because it is now "
        "available and the published panel's stated reason for omitting it no "
        "longer holds.")

    fig, axes = plt.subplots(1, 2, figsize=(W2, 0.95 * W1),
                             gridspec_kw={"width_ratios": [1.25, 1.0],
                                          "wspace": 0.40})
    ax = axes[0]
    ys = np.arange(len(d3a))[::-1]
    off = 0.17
    for y, r in zip(ys, d3a.itertuples()):
        for val, sign, col in ((r.effect_LUAD, +1, BLUE),
                               (r.effect_LUSC, -1, VERM)):
            ax.plot([0, val], [y + sign * off, y + sign * off], color=col,
                    lw=1.0, zorder=2)
            ax.plot([val], [y + sign * off], "o", ms=4.0, color=col,
                    mec="white", mew=0.6, zorder=3)
    zero_line(ax)
    ax.set_yticks(ys)
    ax.set_yticklabels([f.replace("NRP_", "") for f in d3a.family])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Pooled competitive effect")
    ax.set_ylim(-0.6, len(d3a) - 0.4)
    ax.legend(handles=[Line2D([], [], color=HIST[h], lw=1.0, marker="o",
                              ms=4.0, mec="white", mew=0.6,
                              label=HIST_LABEL[h])
                       for h in ("LUAD", "LUSC")],
              loc="lower left", handlelength=1.4)
    panel(ax, "a", dx=-0.30)

    ax = axes[1]
    for x, r in enumerate(d3b.itertuples()):
        ax.bar([x], [r.effect], width=0.62, color=HIST[r.histology], zorder=2,
               edgecolor="white", linewidth=0.8)
        ax.text(x, r.effect - 0.06, ("%+.2f" % r.effect), ha="center",
                va="top", fontsize=6, color=INK)
    zero_line(ax, vertical=False)
    ax.set_xticks(list(range(len(d3b))))
    ax.set_xticklabels(d3b.cohort.tolist(), rotation=30, ha="right")
    ax.set_ylabel("NRP_axon_guidance effect")
    ax.set_ylim(-1.45, 0.12)
    ax.text(0.5, 0.04, f"no histology difference (p = {FAMILIES[1][3]:.4g})",
            transform=ax.transAxes, ha="center", fontsize=6, color=MUTED)
    panel(ax, "b", dx=-0.24)

    save(fig, out, "figure3_three_families")


# --------------------------------------------------------------------------
# Figure 4 -- per-gene structure, built entirely from the CSVs
# --------------------------------------------------------------------------
def _pool(d: pd.DataFrame):
    w = 1.0 / np.maximum(np.asarray(d.se, float) ** 2, 1e-18)
    return float((w * d.effect).sum() / w.sum()), float(np.sqrt(1.0 / w.sum()))


def _pooled_genes(sub: pd.DataFrame, highlight) -> pd.DataFrame:
    out = []
    for gene, d in sub.groupby("gene", observed=True):
        m, se = _pool(d)
        out.append({"gene": gene, "effect_pooled": m, "se_pooled": se,
                    "z_pooled": m / se if se > 0 else np.nan,
                    "n_cohorts": int(len(d)),
                    "highlighted": bool(gene in highlight)})
    df = pd.DataFrame(out)
    df["share"] = df.effect_pooled / df.effect_pooled.abs().sum()
    return df.sort_values("effect_pooled", key=abs, ascending=False)


def _ranked_bars(ax, gp: pd.DataFrame, title: str) -> None:
    ys = np.arange(len(gp))[::-1]
    for y, r in zip(ys, gp.itertuples()):
        hot = bool(r.highlighted)
        # diverging pair for sign; GREEN stays reserved for controls
        col = (VERM if r.effect_pooled > 0 else BLUE) if hot else FAINT
        ax.barh([y], [r.effect_pooled], height=0.68, color=col, zorder=2,
                edgecolor="white", linewidth=0.7)
        if hot or abs(r.z_pooled) >= 1.96:
            ax.text(r.effect_pooled + (0.07 if r.effect_pooled >= 0
                                       else -0.07), y,
                    "%+.2f" % r.effect_pooled, va="center",
                    ha="left" if r.effect_pooled >= 0 else "right",
                    fontsize=5.8, color=INK,
                    fontweight="bold" if hot else "normal")
    zero_line(ax)
    ax.set_yticks(ys)
    ax.set_yticklabels(gp.gene.tolist())
    ax.tick_params(axis="y", length=0)
    for lab, hot in zip(ax.get_yticklabels(), gp.highlighted):
        if hot:
            lab.set_fontweight("bold")
    ax.set_xlabel("Pooled per-gene competitive effect")
    ax.set_title(title, loc="left", color=INK)
    lo, hi = float(gp.effect_pooled.min()), float(gp.effect_pooled.max())
    span = max(abs(lo), abs(hi))
    ax.set_xlim(min(lo, 0) - (0.22 * span if lo < 0 else 0.05 * span),
                max(hi, 0) + (0.22 * span if hi > 0 else 0.05 * span))


def figure4(results: Path, out: Path, sd: SourceData) -> None:
    pg_path = results / "per_gene" / "per_gene.csv"
    if not pg_path.exists():
        print("  skipped Figure 4: " + str(pg_path) + " not found")
        return
    d = pd.read_csv(pg_path)
    sd.note_input(pg_path, len(d))

    fig = plt.figure(figsize=(W2, 2.3 * W1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0],
                          hspace=0.42, wspace=0.52)

    for key, mod, hist, hl, title in (
            ("a", "NRP_neurotrophic", "LUSC", {"ARTN", "GDNF", "NGF"},
             "NRP_neurotrophic, squamous"),
            ("b", "NRP_receptor", "LUAD", {"GRIA1", "ADRB1", "ADRB2"},
             "NRP_receptor, adenocarcinoma")):
        ax = fig.add_subplot(gs[0, 0 if key == "a" else 1])
        sub = d[(d.module == mod) & (d.histology == hist)]
        if len(sub):
            gp = sd.record("figure4_" + key, _pooled_genes(sub, hl), "csv",
                           str(pg_path),
                           "Inverse-variance pooled across the cohorts in "
                           "per_gene.csv for module=" + mod
                           + ", histology=" + hist + ".")
            _ranked_bars(ax, gp, title)
        panel(ax, key, dx=-0.30)

    # --- c: two-cohort replication scatter -----------------------------
    ax = fig.add_subplot(gs[1, 0])
    scatter_rows, drawn = [], False
    for hist, mod, mark in (("LUSC", "NRP_neurotrophic", "o"),
                            ("LUAD", "NRP_receptor", "s"),
                            ("LUSC", "NRP_receptor", "^")):
        sub = d[(d.module == mod) & (d.histology == hist)]
        if not len(sub):
            continue
        cohorts = sorted(sub.project.unique())
        if len(cohorts) != 2:
            continue
        piv = sub.pivot(index="gene", columns="project",
                        values="effect").dropna()
        if not len(piv):
            continue
        labels = LABEL_POINTS.get((hist, mod), {})
        for gene in piv.index:
            scatter_rows.append({
                "module": mod, "histology": hist,
                "cohort_x": cohorts[0], "cohort_y": cohorts[1],
                "gene": gene,
                "effect_x": float(piv.loc[gene, cohorts[0]]),
                "effect_y": float(piv.loc[gene, cohorts[1]]),
                "labelled": bool(gene in labels)})
        ax.plot(piv[cohorts[0]], piv[cohorts[1]], mark, ms=3.2,
                color=HIST[hist], mec="white", mew=0.5, alpha=0.9, zorder=3,
                label=mod.replace("NRP_", "") + ", "
                + HIST_LABEL[hist].lower())
        for gene, off in labels.items():
            if gene in piv.index:
                ax.annotate(gene,
                            xy=(piv.loc[gene, cohorts[0]],
                                piv.loc[gene, cohorts[1]]),
                            xytext=off, textcoords="offset points",
                            fontsize=5.8, color=INK)
        drawn = True
    if scatter_rows:
        sd.record("figure4_c", pd.DataFrame(scatter_rows), "csv",
                  str(pg_path),
                  "Per-cohort effects, one row per gene per series.")
    if drawn:
        m = float(np.abs(np.array(ax.get_xlim() + ax.get_ylim())).max())
        ax.plot([-m, m], [-m, m], color=MUTED, lw=0.6, ls=(0, (3, 2)),
                zorder=1)
        ax.set_xlim(-m, m)
        ax.set_ylim(-m, m)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", handlelength=1.0, markerscale=1.1)
    zero_line(ax)
    zero_line(ax, vertical=False)
    ax.set_xlabel("Effect, cohort 1 (TCGA)")
    ax.set_ylabel("Effect, cohort 2 (CPTAC)")
    panel(ax, "c")

    # --- d: leave-one-out dominance, C1 --------------------------------
    ax = fig.add_subplot(gs[1, 1])
    vpath = results / "per_gene" / "verdicts.csv"
    if vpath.exists():
        v_all = pd.read_csv(vpath)
        sd.note_input(vpath, len(v_all))
        v = v_all.dropna(subset=["C1_max_loo_drop"]).copy()
        v = v.sort_values("C1_max_loo_drop")
        v["C1_percent"] = 100.0 * v.C1_max_loo_drop
        v["is_control"] = v.module.astype(str).str.startswith(PC_PREFIX)
        keep = [c for c in ("module", "histology", "pooled_module_effect",
                            "C1_max_loo_drop", "C1_percent", "C1_gene",
                            "C2_sign_concordance", "verdict", "is_control")
                if c in v.columns]
        v = sd.record("figure4_d", v[keep], "csv", str(vpath),
                      "Rows with C1 undefined (module effect within "
                      "|z| < 1.96 of zero) are excluded by design; "
                      + str(len(v_all) - len(v)) + " row(s) dropped.")
        ys = np.arange(len(v))
        for y, r in zip(ys, v.itertuples()):
            col = GREEN if r.is_control else HIST.get(r.histology, MUTED)
            ax.barh([y], [r.C1_percent], height=0.6, color=col, zorder=2,
                    edgecolor="white", linewidth=0.7)
            ax.text(r.C1_percent + 1.2, y, str(r.C1_gene), va="center",
                    fontsize=5.8, color=INK)
        ax.axvline(50, color=ORANGE, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.text(50, len(v) - 0.3, "single-gene", fontsize=6, color=ORANGE,
                ha="center", va="bottom")
        ax.axvline(30, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([
            str(r.module).replace("NRP_", "").replace(PC_PREFIX + "_", "")
            + "  [" + str(r.histology) + "]" for r in v.itertuples()])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("C1, largest leave-one-out drop (%)")
        ax.set_xlim(0, 72)
    else:
        print("  Figure 4d: verdicts.csv not found, panel left empty")
    panel(ax, "d", dx=-0.42)

    save(fig, out, "figure4_per_gene")


# --------------------------------------------------------------------------
# Figure 5 -- controls and confounds
# --------------------------------------------------------------------------
# Bulk rows, in the panel's published order, and their control modules.
_CTL_BULK = ["TCGA-LUAD", "CPTAC-LUAD", "TCGA-LUSC", "CPTAC-LSCC"]
# LuCA rows: (label, stage directory). The MATCHED runs -- Fig. 5a's published
# LuCA constants are these runs' values to two decimals (3.195611 -> +3.20,
# 2.904171 -> +2.90), not the unmatched ones.
_CTL_LUCA = [("LuCA-LUAD-epithelial", "luca_stage1_epithelial_matched"),
             ("LuCA-LUAD-all",        "luca_stage1_all_matched")]
# Deviation D-5: LuCA's preregistered olfactory control has ZERO of its 10
# members present in the 17,764-gene set, so pancreatic_acinar is the primary
# substitute. The bulk cohorts keep the olfactory control. The two modalities
# therefore plot DIFFERENT modules on one axis, which the legend must say
# (ledger C20).
_CTL_POS = "positive_control_proliferation"
_CTL_NEG_BULK = "negative_control_olfactory"
_CTL_NEG_LUCA = "D5_pancreatic_acinar"


def _one_z(df, path, project, module):
    """The z for one (project, module), or an error naming where we looked.

    Deliberately no fallback to CONTROLS_PUBLISHED. A panel that silently
    reverts to transcribed constants when a run is missing looks correct and
    is unverifiable -- which is how these two LuCA rows went unregenerated.
    """
    hit = df[(df["project"].astype(str) == project)
             & (df["module"].astype(str) == module)]
    if len(hit) != 1:
        raise SystemExit(
            f"figure5a: expected exactly 1 row for ({project}, {module}) in "
            f"{path}, found {len(hit)}. Run the producing stage; do not plot "
            f"this panel from constants.")
    return float(hit["z"].iloc[0])


# f2_ischemia.csv is LONG format: one row per (module, axis), where `axis` is
# SMTSISCH / SMRIN / SMATSSCR for the three nuisance axes and also
# adjusted_beta / quadratic for the fitted terms. `rho` therefore holds the
# rank correlation on an axis row and the coefficient on an adjusted_beta row.
#
# The panel's short labels are kept so the published figure is unchanged.
_ISCH_ROWS = [
    ("NRP_neurotrophic",               "NRP_neurotrophic"),
    ("NRP_axon_guidance",              "NRP_axon_guidance"),
    ("NRP_receptor",                   "NRP_receptor"),
    ("humoral_cachexia",               "humoral_cachexia"),
    ("positive_control_proliferation", "proliferation"),
    ("negative_control_olfactory",     "olfactory"),
]


def _ischaemia_from_runs(results: Path):
    """Panel (c)'s six rows, read from the GTEx F2 output.

    The verdict comes from the script's own `tracks` flag on the SMTSISCH row,
    not from re-applying a |rho| threshold here. Those FAIL calls are what
    disqualify NRP_receptor and NRP_axon_guidance from the field-effect
    analysis, so the panel reports the analysis's conclusion rather than
    recomputing it.
    """
    path = results / "ischemia" / "f2_ischemia.csv"
    if not path.is_file():
        raise SystemExit(
            f"figure5c: {path} missing -- run ischemia. It reads GTEx lung "
            f"v8 (data.gtex_dir), not the bulk cohorts.")
    d = pd.read_csv(path)
    rows = []
    for src, label in _ISCH_ROWS:
        def one(axis):
            h = d[(d["module"].astype(str) == src)
                  & (d["axis"].astype(str) == axis)]
            if len(h) != 1:
                raise SystemExit(
                    f"figure5c: expected 1 row for ({src}, {axis}) in {path}, "
                    f"found {len(h)}. Do not plot this panel from constants.")
            return h.iloc[0]
        a, b = one("SMTSISCH"), one("adjusted_beta")
        rows.append({"module": label,
                     "rho_vs_ischaemic_time": float(a["rho"]),
                     "adjusted_beta": float(b["rho"]),
                     "verdict": "FAIL" if bool(a["tracks"]) else "PASS"})
    df = pd.DataFrame(rows)

    pub = {m: (r, b, v) for m, r, b, v in ISCHAEMIA_PUBLISHED}
    for r in df.itertuples():
        pr, pb, pv = pub[r.module]
        if (abs(pr - r.rho_vs_ischaemic_time) > 0.0005
                or abs(pb - r.adjusted_beta) > 0.0005 or pv != r.verdict):
            print(f"  figure5c: DIFFERS FROM PUBLISHED for {r.module}: "
                  f"published {pr:+.3f}/{pb:+.3f}/{pv}  derived "
                  f"{r.rho_vs_ischaemic_time:+.3f}/{r.adjusted_beta:+.3f}/"
                  f"{r.verdict}")
    return df, str(path)


def _controls_from_runs(results: Path):
    """Panel (a)'s six rows, read from the run outputs."""
    rows, paths = [], []

    bulk_p = results / "stage1" / "per_cohort.csv"
    if not bulk_p.is_file():
        raise SystemExit(f"figure5a: {bulk_p} missing -- run stage1.")
    bulk = pd.read_csv(bulk_p)
    paths.append(str(bulk_p))
    for c in _CTL_BULK:
        rows.append({"analysis": c,
                     "positive_control_z": _one_z(bulk, bulk_p, c, _CTL_POS),
                     "negative_control_z": _one_z(bulk, bulk_p, c,
                                                  _CTL_NEG_BULK)})

    for label, stage in _CTL_LUCA:
        lp = results / stage / "per_cohort.csv"
        if not lp.is_file():
            raise SystemExit(
                f"figure5a: {lp} missing -- run {stage}. Fig. 5a's LuCA rows "
                f"come from the MATCHED runs.")
        d = pd.read_csv(lp)
        paths.append(str(lp))
        rows.append({"analysis": label,
                     "positive_control_z": _one_z(d, lp, label, _CTL_POS),
                     "negative_control_z": _one_z(d, lp, label,
                                                  _CTL_NEG_LUCA)})
    return pd.DataFrame(rows), paths


def figure5(results: Path, out: Path, sd: SourceData) -> None:
    _ctl, _ctl_paths = _controls_from_runs(results)
    d5a = sd.record("figure5_a", _ctl, "csv", "; ".join(_ctl_paths),
        "A cohort is interpreted only if the positive control moves and the "
        "negative control stays within |z| <= 2.5. Negative control: "
        "olfactory receptors for the four bulk cohorts, pancreatic_acinar for "
        "the two LuCA arms under deviation D-5.")
    d5b = sd.record("figure5_b", pd.DataFrame([
        {"state": k, "rho_score_vs_depth": v[0], "p_value": v[1]}
        for k, v in DEPTH.items()]), "constants", CONST_SOURCES["DEPTH"],
        "Spearman correlation between module score and library depth, "
        "before and after cell-count matching.")
    _isch, _isch_path = _ischaemia_from_runs(results)
    d5c = sd.record("figure5_c", _isch, "csv", _isch_path,
        "GTEx lung v8, 578 samples, MDE 0.116. rho is Spearman against "
        "ischaemic time (SMTSISCH); verdict is the analysis's own FAIL flag "
        "at |rho| above threshold, not recomputed here.")

    fig, axes = plt.subplots(1, 3, figsize=(W2, 0.92 * W1),
                             gridspec_kw={"width_ratios": [1.25, 1.0, 1.0],
                                          "wspace": 0.55})
    ax = axes[0]
    ys = np.arange(len(d5a))[::-1]
    ax.axvspan(-2.5, 2.5, color=FAINT, alpha=0.5, zorder=0, lw=0)
    for y, r in zip(ys, d5a.itertuples()):
        ax.plot([r.negative_control_z], [y], "o", ms=4.0, color=MUTED,
                mec="white", mew=0.6, zorder=3)
        ax.plot([r.positive_control_z], [y], "o", ms=4.0, color=GREEN,
                mec="white", mew=0.6, zorder=3)
    zero_line(ax)
    ax.set_yticks(ys)
    ax.set_yticklabels(d5a.analysis.tolist())
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Control z")
    ax.set_xlim(-4.2, 10.2)
    ax.set_ylim(-0.85, len(d5a) - 0.15)
    ax.text(0.0, -0.62, "|z| ≤ 2.5", fontsize=6, color=MUTED,
            ha="center", va="center")
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=4.0, color=GREEN, mec="white",
               mew=0.6, label="Positive control"),
        Line2D([], [], ls="", marker="o", ms=4.0, color=MUTED, mec="white",
               mew=0.6, label="Negative control")],
        loc="lower right", handlelength=1.0, ncol=2,
        bbox_to_anchor=(1.0, 1.0))
    panel(ax, "a", dx=-0.62)

    ax = axes[1]
    for i, r in enumerate(d5b.itertuples()):
        col = VERM if r.state == "before" else GREEN
        ax.bar([i], [r.rho_score_vs_depth], width=0.55, color=col, zorder=2,
               edgecolor="white", linewidth=0.8)
        ax.text(i, r.rho_score_vs_depth
                + (-0.03 if r.rho_score_vs_depth < 0 else 0.03),
                "p = " + ("%.3f" % r.p_value), ha="center",
                va="top" if r.rho_score_vs_depth < 0 else "bottom",
                fontsize=6, color=INK)
    zero_line(ax, vertical=False)
    ax.set_xticks(list(range(len(d5b))))
    ax.set_xticklabels(["Unmatched", "Cell-count\nmatched"])
    ax.set_ylabel("ρ (module score, library depth)")
    ax.set_ylim(-0.56, 0.34)
    ax.set_xlim(-0.6, len(d5b) - 0.4)
    panel(ax, "b", dx=-0.42)

    ax = axes[2]
    v = d5c.sort_values("rho_vs_ischaemic_time").reset_index(drop=True)
    for y, r in enumerate(v.itertuples()):
        col = VERM if r.verdict == "FAIL" else MUTED
        ax.barh([y], [r.rho_vs_ischaemic_time], height=0.62, color=col,
                zorder=2, edgecolor="white", linewidth=0.7)
        if r.verdict == "FAIL":
            ax.text(r.rho_vs_ischaemic_time
                    + (0.03 if r.rho_vs_ischaemic_time > 0 else -0.03), y,
                    "FAIL", va="center",
                    ha="left" if r.rho_vs_ischaemic_time > 0 else "right",
                    fontsize=5.8, color=VERM, fontweight="bold")
    zero_line(ax)
    ax.set_yticks(list(range(len(v))))
    ax.set_yticklabels([m.replace("NRP_", "") for m in v.module])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("ρ (module score, ischaemic time)")
    ax.set_xlim(-0.62, 0.72)
    panel(ax, "c", dx=-0.52)

    save(fig, out, "figure5_controls")


# --------------------------------------------------------------------------
# Figure 6 -- genome-wide calibration of the single-gene tests
# --------------------------------------------------------------------------
GENE_ORDER = ["NGF", "NTF3", "NTF4", "GDNF", "BDNF", "ARTN"]


def figure6(results: Path, out: Path, sd: SourceData) -> None:
    gpath = results / "genomewide" / "genomewide_genes.csv"
    spath = results / "genomewide" / "genomewide_shares.csv"
    if not (gpath.exists() and spath.exists()):
        print("  skipped Figure 6: " + str(gpath) + " not found")
        return
    g = pd.read_csv(gpath)
    s = pd.read_csv(spath)
    sd.note_input(gpath, len(g))
    sd.note_input(spath, len(s))
    cpath = results / "genomewide_count" / "countmodel_genes.csv"
    cm = pd.read_csv(cpath) if cpath.exists() else None
    if cm is not None:
        sd.note_input(cpath, len(cm))

    ncol = 3 if cm is not None else 2
    fig, axes = plt.subplots(
        1, ncol, figsize=(W2, 0.95 * W1),
        gridspec_kw={"width_ratios": ([1.0, 1.35, 1.0] if cm is not None
                                      else [1.0, 1.5]), "wspace": 0.50})

    # --- a: how much of the transcriptome moves ------------------------
    ax = axes[0]
    d = sd.record("figure6_a", s[["project", "histology", "n_pairs",
                                  "pct_q05", "pct_q01",
                                  "pct_absg_gt_08"]].copy(), "csv",
                  str(spath),
                  "Share of all genes reaching each bar in the paired "
                  "self-contained test.")
    xs = np.arange(len(d))
    for x, r in zip(xs, d.itertuples()):
        ax.bar([x], [r.pct_q05], width=0.62, color=HIST[r.histology],
               zorder=2, edgecolor="white", linewidth=0.8)
        ax.text(x, r.pct_q05 + 1.5, "%.0f%%" % r.pct_q05, ha="center",
                va="bottom", fontsize=6, color=INK)
    ax.axhline(5, color=ORANGE, lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax.text(len(d) - 0.45, 7, "5%", fontsize=6, color=ORANGE, ha="right")
    ax.set_xticks(xs)
    ax.set_xticklabels(d.project.tolist(), rotation=30, ha="right")
    ax.set_ylabel("Genes at q < 0.05 (%)")
    ax.set_ylim(0, 85)
    panel(ax, "a", dx=-0.34)

    # --- b: calibrated percentile per gene ------------------------------
    ax = axes[1]
    keep = [x for x in GENE_ORDER if x in set(g.gene)]
    d = sd.record("figure6_b",
                  g[g.gene.isin(keep)][["project", "histology", "gene",
                                        "delta", "g", "q",
                                        "abs_g_percentile",
                                        "rank_by_abs_g"]].copy(),
                  "csv", str(gpath),
                  "Percentile of |g| against all genes in the same cohort.")
    ypos = {gene: i for i, gene in enumerate(keep)}
    ax.axvspan(0, 50, color=FAINT, alpha=0.45, zorder=0, lw=0)
    for r in d.itertuples():
        if r.gene not in ypos:
            continue
        ax.plot([r.abs_g_percentile], [ypos[r.gene]], "o", ms=4.2,
                color=HIST[r.histology], mec="white", mew=0.6, zorder=3)
    ax.axvline(95, color=ORANGE, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.text(95, len(keep) - 0.35, "95th", fontsize=6, color=ORANGE,
            ha="center", va="bottom")
    ax.set_yticks(list(range(len(keep))))
    ax.set_yticklabels(keep)
    ax.tick_params(axis="y", length=0)
    for lab in ax.get_yticklabels():
        if lab.get_text() in ("NGF", "ARTN", "BDNF"):
            lab.set_fontweight("bold")
    ax.set_xlabel("Percentile of |g| within the cohort")
    ax.set_xlim(0, 103)
    ax.set_ylim(-0.6, len(keep) - 0.4)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.2,
                              color=HIST[h], mec="white", mew=0.6,
                              label=HIST_LABEL[h])
                       for h in ("LUAD", "LUSC")],
              loc="upper left", handlelength=1.0)
    panel(ax, "b", dx=-0.24)

    # --- c: count model against log scale -------------------------------
    if cm is not None:
        ax = axes[2]
        d = sd.record("figure6_c",
                      cm[["project", "histology", "gene", "beta",
                          "dispersion", "pct_abs_beta",
                          "pct_abs_g"]].copy(), "csv", str(cpath),
                      "Percentile under the conditional binomial count "
                      "model against percentile on the log scale.")
        for r in d.itertuples():
            ax.plot([r.pct_abs_g], [r.pct_abs_beta], "o", ms=4.0,
                    color=HIST[r.histology], mec="white", mew=0.6, zorder=3)
            if r.gene in ("NGF", "ARTN", "BDNF"):
                ax.annotate(r.gene, xy=(r.pct_abs_g, r.pct_abs_beta),
                            xytext=(4, 3), textcoords="offset points",
                            fontsize=5.8, color=INK)
        ax.plot([0, 100], [0, 100], color=MUTED, lw=0.6, ls=(0, (3, 2)),
                zorder=1)
        ax.set_xlabel("Percentile, log scale")
        ax.set_ylabel("Percentile, count model")
        ax.set_xlim(0, 103)
        ax.set_ylim(0, 103)
        ax.set_aspect("equal")
        panel(ax, "c", dx=-0.34)

    save(fig, out, "figure6_calibration")


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    ap.add_argument("--figures", default="2,3,4,5,6",
                    help="comma-separated subset, e.g. 4")
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--no-source-data", action="store_true",
                    help="draw the figures without writing source data")
    a = ap.parse_args()
    set_style()
    want = {s.strip() for s in str(a.figures).split(",") if s.strip()}
    sd = SourceData(a.out, enabled=not a.no_source_data)

    print("Figures -> " + str(a.out))
    if "2" in want:
        figure2(a.results, a.out, sd)
    if "3" in want:
        figure3(a.results, a.out, sd)
    if "4" in want:
        figure4(a.results, a.out, sd)
    if "5" in want:
        figure5(a.results, a.out, sd)
    if "6" in want:
        figure6(a.results, a.out, sd)
    sd.finish(Path(__file__).resolve(), a.seed)
    print("\nPanels from CONSTANTS (verify against result files): "
          "2a-2c, 3a-3b, 5a-5c.")
    print("Panels from committed CSVs: 4a-4d, 6a-6c.")


if __name__ == "__main__":
    main()
