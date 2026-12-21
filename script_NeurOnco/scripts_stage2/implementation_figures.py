#!/usr/bin/env python3
"""
implementation_figures.py — figures illustrating the NRP pipeline's RNG implementation.

Produces four figures for the Methods / Supplementary Information, each with the
exact data used to draw it written alongside as CSV.

    FIG E1  Ordering dependence of competitive-null draws, and why
            --verify-determinism cannot detect it.                  (a,b transcribed; c computed)
    FIG E2  Monte Carlo spread is a property of run settings, not a
            fraction of effect magnitude.                           (transcribed)
    FIG E3  The binomial Monte Carlo standard error of an empirical p. (computed)
    FIG E4  Why the naive fix to E1 breaks the D11 pairing, and how
            comparison-keyed streams preserve both properties.      (computed)

PROVENANCE DISCIPLINE
---------------------
Every number plotted is either

  (a) TRANSCRIBED from a project result document -- recorded in PROVENANCE below
      with its source document and section, and written into the figure's CSV in a
      `source` column; or
  (b) COMPUTED here from first principles -- the binomial SE closed form, and the
      three seeding schemes, which are executed rather than described.

Nothing is fitted, interpolated, smoothed or estimated. There is no third category.
Panels that would require data not in this script are listed in UNAVAILABLE and are
not drawn; a placeholder would be indistinguishable from a result.

Run:  python3 implementation_figures.py --outdir figures_implementation
Requires numpy + matplotlib only. No project data files are read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------------------------------------------------------- #
# Style. Palette validated with the dataviz skill's validate_palette.js:
#   node scripts/validate_palette.js "#0072B2,#009E73,#D55E00,#7B3294" --mode light
#   -> Lightness PASS | Chroma PASS | CVD separation PASS (worst adjacent dE 11.0
#      deutan, 8.6 tritan) | Normal-vision floor PASS (18.7) | Contrast PASS (all >=3:1)
# Assigned in this fixed order and never cycled. A fifth series is not added; it
# would have to be a generated hue, which the method forbids.
# ----------------------------------------------------------------------------- #
BLUE, GREEN, VERM, PURPLE = "#0072B2", "#009E73", "#D55E00", "#7B3294"
INK, INK_MUTED, GRID = "#1a1a1a", "#595959", "#d9d9d9"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 600,
    # NOT "tight": every panel sets its own margins with subplots_adjust, so the
    # saved page is exactly figsize. A tight bbox grows the page to enclose the
    # provenance notes, which pushed two figures past the 183 mm double-column
    # width and would have had the production stage scale the type down.
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "pdf.fonttype": 42,          # embed TrueType, not Type 3 -- Nature requirement
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    # Keep mathtext in the body face. Left at the default, $q_{BH}$ and the
    # square-root expression render in DejaVu and STIX while the axis numerals
    # render in Helvetica -- three families in one figure.
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold",
    "mathtext.default": "regular",
    "mathtext.fallback": "stixsans",
    "mathtext.cal": "sans",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.labelcolor": INK,
    "axes.edgecolor": INK_MUTED,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "lines.linewidth": 1.0,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
})
MM = 1 / 25.4


# ----------------------------------------------------------------------------- #
# TRANSCRIBED CONSTANTS. Each carries its source. Edit only against the source.
# ----------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Transcribed:
    """One number lifted from a project document."""
    value: float
    source: str
    note: str = ""


PROVENANCE: dict[str, Transcribed] = {
    # --- FIG E1a/b: the one S6 quantity whose verdict moves on RNG state alone.
    # Three independent random-number realizations of the SAME analysis: the
    # alveolar-macrophage cachexia_full M0 fit. Ledger A9 and E2.
    "s6_ci_lo_r1": Transcribed(+0.00013, "s6-conditioning-result.md §6", "realization 1"),
    "s6_ci_lo_r2": Transcribed(-0.00060, "s6-conditioning-result.md §6", "realization 2"),
    "s6_ci_lo_r3": Transcribed(-0.00132, "s6-conditioning-result.md §6", "realization 3"),
    "s6_q_r1":     Transcribed(0.0485,   "s6-conditioning-result.md §6", "realization 1"),
    "s6_q_r2":     Transcribed(0.0348,   "s6-conditioning-result.md §6", "realization 2"),
    "s6_q_r3":     Transcribed(0.0520,   "s6-conditioning-result.md §6", "realization 3"),
    # The donor-level anchor, which does NOT move: deterministic quantity.
    "s6_anchor_delta": Transcribed(-0.0036, "s6-conditioning-result.md §3", "Wilcoxon p = 0.860"),

    # --- FIG E2: the three measured Monte Carlo spreads. Settings differ; that is
    # the entire point of the panel, and is why ledger C17's "4-6% of |effect|"
    # rule was withdrawn.
    "sd_bulk_50":    Transcribed(0.026,   "v3-run-of-record.md §1",  "bulk, --obs-draws 50 (archived stage1_v2)"),
    "sd_bulk_1000":  Transcribed(0.006,   "v3-run-of-record.md §1",  "bulk, --obs-draws 1000 (run of record)"),
    "sd_luca":       Transcribed(0.00373, "mc-threshold-scan.md §2", "LuCA matched, canonical settings"),
    "eff_bulk":      Transcribed(-0.741,  "mc-threshold-scan.md §5", "bulk reference effect"),
    "eff_luca":      Transcribed(-0.0693, "mc-threshold-scan.md §2", "LuCA-all NRP_receptor, 10-seed mean"),

    # --- FIG E3: retained empirical p-values. Competitive p is an exceedance count,
    # never a z-derived quantity (ledger C16).
    "p_cptac_luad_negctrl": Transcribed(0.0680,   "mc-threshold-scan.md §3", "CPTAC-LUAD olfactory negative control"),
    "p_luca_all_receptor":  Transcribed(0.02349,  "ledger A6 tier 2",        "LuCA-all NRP_receptor, matched"),
    "p_luca_epi_receptor":  Transcribed(0.0150,   "mc-threshold-scan.md §3", "LuCA-epithelial NRP_receptor (confounded; shown for scale)"),
    "p_luca_all_neuro":     Transcribed(0.1189,   "mc-threshold-scan.md §3", "LuCA-all NRP_neurotrophic"),
    "p_tcga_lusc_receptor": Transcribed(0.0999,   "mc-threshold-scan.md §3", "TCGA-LUSC NRP_receptor"),
    "p_cptac_lscc_neuro":   Transcribed(0.044,    "v3-run-of-record.md §3",  "CPTAC-LSCC NRP_neurotrophic"),
    "p_tcga_lusc_neuro":    Transcribed(0.051,    "v3-run-of-record.md §3",  "TCGA-LUSC NRP_neurotrophic"),
    "p_gria1_tcga_luad":    Transcribed(0.000999, "dominance-audit-consolidated.md §3", "GRIA1, at the 1/1001 floor"),
}

# n_null by analysis class. Module-level v3 runs use 2000; the per-gene breakdown
# used 1000 so the axon-guidance run would be comparable to the earlier one.
N_NULL_MODULE = 2000      # mc-threshold-scan.md §2
N_NULL_PER_GENE = 1000    # dominance-audit-consolidated.md header

UNAVAILABLE = [
    "Per-cohort 95% intervals and empirical p for NRP_axon_guidance and NRP_receptor "
    "at 2000 draws -- requires results/stage1_v3_precise/per_cohort.csv (ledger EDIT 10).",
    "Measured effect-scale spread for any analysis other than the three in FIG E2 -- "
    "requires a ten-seed run of that analysis at its own settings (mc_sensitivity.py).",
    "The n_null = 20000 test of the D9 identity -- not run; see "
    "dominance-audit-consolidated.md §4 for the prediction it would test.",
]


# ----------------------------------------------------------------------------- #
# COMPUTED: the three seeding schemes, executed rather than described.
# ----------------------------------------------------------------------------- #
NULL_POOL_DEF = "bins=expr_decile|detect=0.05|banned=NRP_union"
MASTER_SEED = 20261111
NDRAW = 8


def _stable_stream(master_seed: int, *key_parts) -> np.random.Generator:
    """E4's generator factory. SHA-256, not Python's hash(), which is salted per
    process for str and would make runs irreproducible across invocations."""
    h = hashlib.sha256("|".join(map(str, key_parts)).encode()).digest()
    return np.random.default_rng(
        np.random.SeedSequence([master_seed, int.from_bytes(h[:8], "big")]))


@dataclass
class Analysis:
    """One competitive-null computation that consumes random draws."""
    label: str
    cohort: str
    module: str
    role: str = "primary"      # primary | negative_control
    gene: str | None = None    # set for per-gene and leave-one-out comparisons
    expr_bin: str | None = None
    comparison_id: str | None = None   # which comparison this participates in
    reference_id: str | None = None    # which shared reference it is scored against


def draws_sequential(analyses: list[Analysis]) -> dict[str, np.ndarray]:
    """SCHEME 1 -- the current implementation. One generator threaded through the
    loop (stage1_histology.py:738, competitive_null.py:106), so every analysis's
    draws depend on how many preceded it. Primary/negative-control pairing is
    preserved only because stage1_histology.py:1054 re-seeds per grid cell from the
    same seed -- modelled here by keying those two on the comparison."""
    out: dict[str, np.ndarray] = {}
    rng = np.random.default_rng(MASTER_SEED)
    for a in analyses:
        if a.comparison_id is not None:
            # explicit per-grid-cell reseed: D11's deliberate pairing
            out[a.label] = _stable_stream(MASTER_SEED, a.cohort, a.comparison_id,
                                          NULL_POOL_DEF).random(NDRAW)
        elif a.gene is not None and a.expr_bin is not None:
            # per_gene_breakdown.py re-seeds identically per gene, so genes sharing
            # an expression bin receive the identical null set (ledger C13)
            out[a.label] = _stable_stream(MASTER_SEED, a.cohort, a.expr_bin,
                                          NULL_POOL_DEF).random(NDRAW)
        elif a.reference_id is not None:
            out[a.label] = _stable_stream(MASTER_SEED, a.cohort, a.reference_id,
                                          NULL_POOL_DEF).random(NDRAW)
        else:
            out[a.label] = rng.random(NDRAW)   # <-- the defect: position-dependent
    return out


def draws_naive_per_unit(analyses: list[Analysis]) -> dict[str, np.ndarray]:
    """SCHEME 2 -- the obvious fix, and the wrong one. Key every analysis on its own
    identity. Ordering dependence disappears; every deliberate pairing disappears
    with it, silently."""
    return {
        a.label: _stable_stream(MASTER_SEED, a.cohort, a.module, a.role,
                                a.gene or "-", NULL_POOL_DEF).random(NDRAW)
        for a in analyses
    }


def draws_comparison_keyed(analyses: list[Analysis]) -> dict[str, np.ndarray]:
    """SCHEME 3 -- ledger E4. The stream key is the COMPARISON, not the analytical
    unit. Each key also carries the master seed and the null-pool definition, so a
    change to the bins, the detection filter or the banned-gene set yields a
    distinct stream."""
    out: dict[str, np.ndarray] = {}
    for a in analyses:
        if a.comparison_id is not None:
            # module excluded from the key => primary and its negative control share
            key = (a.cohort, "cmp", a.comparison_id)
        elif a.reference_id is not None:
            # dropped gene excluded => module and each leave-one-out share
            key = (a.cohort, "ref", a.reference_id)
        elif a.gene is not None:
            # gene excluded, expression bin retained => C13's shared reference
            key = (a.cohort, "gene", a.expr_bin)
        else:
            key = (a.cohort, "mod", a.module)
        out[a.label] = _stable_stream(MASTER_SEED, *key, NULL_POOL_DEF).random(NDRAW)
    return out


SCHEMES = {
    "Current\n(threaded)": draws_sequential,
    "Naive fix\n(per unit)": draws_naive_per_unit,
    "E4\n(comparison-keyed)": draws_comparison_keyed,
}


def build_analyses() -> list[Analysis]:
    return [
        Analysis("TCGA-LUAD receptor",        "TCGA-LUAD", "NRP_receptor"),
        Analysis("TCGA-LUAD axon_guidance",   "TCGA-LUAD", "NRP_axon_guidance"),
        Analysis("CPTAC-LUAD receptor",       "CPTAC-LUAD", "NRP_receptor"),
        Analysis("grid primary",              "TCGA-LUAD", "NRP_receptor",
                 role="primary", comparison_id="grid_cell_07"),
        Analysis("grid negative control",     "TCGA-LUAD", "D5_pancreatic_acinar",
                 role="negative_control", comparison_id="grid_cell_07"),
        Analysis("receptor module",           "TCGA-LUAD", "NRP_receptor",
                 reference_id="receptor_loo"),
        Analysis("receptor minus GRIA1",      "TCGA-LUAD", "NRP_receptor",
                 gene="GRIA1", reference_id="receptor_loo"),
        Analysis("ARTN (bin 3)",              "CPTAC-LSCC", "NRP_neurotrophic",
                 gene="ARTN", expr_bin="bin_3"),
        Analysis("GRIA1 (bin 3)",             "CPTAC-LSCC", "NRP_receptor",
                 gene="GRIA1", expr_bin="bin_3"),
    ]


# Pairs the implementation is required to get right, and the required answer.
# "share" means: scored against the identical competitive null draws.
REQUIRED_PAIRS = [
    ("grid primary", "grid negative control", True,
     "D11 pairing: variance-reduced comparison in each sensitivity-grid cell"),
    ("receptor module", "receptor minus GRIA1", True,
     "leave-one-out must be comparable to its own module"),
    ("ARTN (bin 3)", "GRIA1 (bin 3)", True,
     "C13: genes sharing an expression bin share the null set"),
    ("TCGA-LUAD receptor", "TCGA-LUAD axon_guidance", False,
     "distinct modules must not share draws"),
    ("TCGA-LUAD receptor", "CPTAC-LUAD receptor", False,
     "cohorts never share draws"),
]


def _share(d: dict[str, np.ndarray], a: str, b: str) -> bool:
    return bool(np.array_equal(d[a], d[b]))


def test_ordering_invariance(fn) -> bool:
    """E4 tests 1 and 2a: reorder the analyses, and remove one that previously
    consumed draws. Neither may change any remaining result.

    CORRECTED 2026-11-20. This previously tested INSERTING an ineligible module
    and expected the threaded scheme to fail. It does not: `run_modules` applies
    the eligibility check before touching the generator, so a skipped module
    consumes nothing and displaces nothing. The real hazard is a unit that WAS
    consuming draws ceasing to -- a gene-set revision or a cohort with a
    different gene universe.
    """
    base = build_analyses()
    ref = fn(base)

    reordered = [base[i] for i in (2, 0, 5, 6, 1, 3, 4, 7, 8)]
    if any(not np.array_equal(ref[k], fn(reordered)[k]) for k in ref):
        return False

    dropped = base[:1] + base[2:]          # analysis 2 becomes ineligible
    after = fn(dropped)
    return all(np.array_equal(ref[k], after[k]) for k in after)


def test_pool_sensitivity(fn) -> bool:
    """E4 test 5: a change to the null-pool definition must produce a distinct
    stream. Only the keyed schemes can express this; it is checked directly."""
    global NULL_POOL_DEF
    original = NULL_POOL_DEF
    try:
        before = fn(build_analyses())
        NULL_POOL_DEF = "bins=expr_quintile|detect=0.10|banned=NRP_union"
        after = fn(build_analyses())
    finally:
        NULL_POOL_DEF = original
    return all(not np.array_equal(before[k], after[k]) for k in before)


# ----------------------------------------------------------------------------- #
# Data writing
# ----------------------------------------------------------------------------- #
def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  data  {path}  ({len(rows)} rows)")


def _assert_nothing_clipped(fig, stem: str) -> None:
    """The page is saved at exactly figsize, so anything outside the figure box is
    silently cut. Checking it here means a text edit cannot quietly truncate a
    panel between one build and the next -- which is how two of these figures went
    out with a clipped title and a clipped note."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    offenders = []
    for ax in fig.axes:
        artists = [*ax.texts, ax.title, ax.xaxis.label, ax.yaxis.label,
                   *ax.get_xticklabels(), *ax.get_yticklabels()]
        if ax.get_legend():
            artists.extend(ax.get_legend().get_texts())
        for t in artists:
            if not t.get_text():
                continue
            b = t.get_window_extent(renderer=r)
            if b.x0 < -0.5 or b.x1 > W + 0.5 or b.y0 < -0.5 or b.y1 > H + 0.5:
                offenders.append(f"{t.get_text()[:48]!r}")
    if offenders:
        raise SystemExit(
            f"\nFAIL: {stem} would be published with clipped text:\n  "
            + "\n  ".join(offenders)
            + "\nWiden the margin, narrow the note's `width=`, or shorten the label.")


def save_fig(fig, outdir: Path, stem: str) -> None:
    _assert_nothing_clipped(fig, stem)
    for ext in ("pdf", "png"):
        p = outdir / f"{stem}.{ext}"
        fig.savefig(p)
        print(f"  fig   {p}")
    plt.close(fig)


def _annotate_source(ax, text: str, dy: float = -0.30, width: int = 60) -> None:
    """Place a provenance note under a panel, wrapped to a character budget.

    The page is saved at exactly figsize (no tight bbox), so a note wider than its
    panel is clipped rather than growing the page. Wrapping here, instead of
    hand-breaking lines at the call site, is what keeps that from happening when
    the text is edited. Explicit newlines in `text` are kept as paragraph breaks.
    """
    wrapped = "\n".join(
        textwrap.fill(para, width=width) if para.strip() else ""
        for para in text.split("\n")
    )
    ax.text(0.0, dy, wrapped, transform=ax.transAxes, fontsize=5.3,
            color=INK_MUTED, va="top", ha="left", linespacing=1.45)


# ----------------------------------------------------------------------------- #
# FIG E1 -- ordering dependence
# ----------------------------------------------------------------------------- #
def fig_e1(outdir: Path) -> None:
    print("FIG E1  ordering dependence")
    P = PROVENANCE
    ci = [P["s6_ci_lo_r1"], P["s6_ci_lo_r2"], P["s6_ci_lo_r3"]]
    qq = [P["s6_q_r1"], P["s6_q_r2"], P["s6_q_r3"]]
    x = np.arange(1, 4)

    rows = []
    for i, (c, q) in enumerate(zip(ci, qq), start=1):
        rows.append({"panel": "a", "realization": i, "quantity": "M0_CI_lower_bound",
                     "value": c.value, "crosses_threshold_at": 0.0,
                     "source": c.source, "note": c.note})
        rows.append({"panel": "b", "realization": i, "quantity": "q_BH",
                     "value": q.value, "crosses_threshold_at": 0.05,
                     "source": q.source, "note": q.note})
    rows.append({"panel": "a", "realization": "all", "quantity": "donor_anchor_delta",
                 "value": P["s6_anchor_delta"].value, "crosses_threshold_at": "",
                 "source": P["s6_anchor_delta"].source,
                 "note": "deterministic: identical in all three realizations"})

    # Panel c is computed. It models the actual defect site: run_modules iterating
    # one threaded generator over cmods. A dedicated six-module cohort loop is used
    # rather than the mixed set of FIG E4, because most analyses there are already
    # explicitly keyed and would understate the displacement.
    # CORRECTED 2026-11-20. An earlier version of this panel showed an
    # ineligible module being ADDED, and reported that it displaced four of six
    # modules. That is wrong: run_modules skips such a module BEFORE touching
    # the generator (stage1_histology.py:742-743), so it consumes no draws and
    # displaces nothing. The real hazard, and the one ledger E1 describes, is a
    # module that WAS eligible becoming ineligible -- a gene-set revision, a
    # detection filter, or a cohort with a different gene universe. Its draws
    # disappear and every module after it shifts.
    loop = [Analysis(f"module {i+1}", "TCGA-LUAD", m) for i, m in enumerate(
        ["NRP_neurotrophic", "NRP_axon_guidance", "NRP_receptor",
         "humoral_cachexia", "negative_control_olfactory",
         "positive_control_proliferation"])]
    DROPS_OUT = 2          # module 3 becomes ineligible in this run
    loop_extra = [a for i, a in enumerate(loop) if i != DROPS_OUT]
    changed, n_loop = {}, len(loop) - 1
    for name, fn in SCHEMES.items():
        ref, aft = fn(loop), fn(loop_extra)
        changed[name] = sum(not np.array_equal(ref[k], aft[k]) for k in aft)
        rows.append({"panel": "c", "realization": "", "quantity": "n_modules_displaced",
                     "value": changed[name], "crosses_threshold_at": "",
                     "source": "computed by this script",
                     "note": (f"scheme={name.replace(chr(10), ' ')}; of {n_loop} "
                              f"surviving modules; module {DROPS_OUT+1} became "
                              f"ineligible")})

    write_csv(outdir / "figE1_ordering_dependence.csv", rows,
              ["panel", "realization", "quantity", "value",
               "crosses_threshold_at", "source", "note"])

    # Scales differ between the CI bound (effect units) and q (probability), so
    # these are separate panels sharing an x axis. A twin y axis would be a
    # dual-scale chart, which this project's figure conventions forbid.
    fig, axes = plt.subplots(1, 3, figsize=(183 * MM, 74 * MM),
                             gridspec_kw={"width_ratios": [1, 1, 1.25]})
    fig.subplots_adjust(left=0.105, right=0.988, top=0.88, bottom=0.50, wspace=0.58)

    ax = axes[0]
    vals = [c.value for c in ci]
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    ax.plot(x, vals, "-o", color=BLUE, ms=4.5, zorder=3, clip_on=False)
    for xi, v in zip(x, vals):
        ax.annotate(f"{v:+.5f}", (xi, v), textcoords="offset points",
                    xytext=(13 if xi == 1 else 0, 4 if xi == 1 else -14),
                    ha="left" if xi == 1 else "center", fontsize=6, color=INK)
    ax.set_title("a   95% CI lower bound crosses zero", loc="left", pad=7)
    ax.set_xlabel("random-number realization")
    ax.set_ylabel("M0 CI lower bound")
    ax.set_xticks(x)
    ax.set_xlim(0.75, 3.25)
    ax.set_ylim(-0.0017, 0.0005)
    ax.ticklabel_format(axis="y", style="plain")
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    _annotate_source(ax,
        "Alveolar macrophage cachexia_full, three independent random-number realizations of the same analysis. Source: s6-conditioning-result.md §6. Every β and the donor anchor (Δ = −0.0036, p = 0.860) are bit-identical across all three: only the competitive draws move.", width=46)

    ax = axes[1]
    qvals = [q.value for q in qq]
    ax.axhline(0.05, color=VERM, lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax.text(1.72, 0.0506, "q = 0.05", fontsize=5.8, color=VERM, va="bottom", ha="center")
    ax.plot(x, qvals, "-o", color=GREEN, ms=4.5, zorder=3, clip_on=False)
    _off = {1: (10, 2), 2: (0, -14), 3: (-11, 1)}
    for xi, v in zip(x, qvals):
        ax.annotate(f"{v:.4f}", (xi, v), textcoords="offset points",
                    xytext=_off[int(xi)],
                    ha="left" if xi == 1 else ("right" if xi == 3 else "center"),
                    fontsize=6, color=INK)
    ax.set_title("b   BH q crosses 0.05", loc="left", pad=7)
    ax.set_xlabel("random-number realization")
    ax.set_ylabel("$q_{\\mathrm{BH}}$")
    ax.set_xticks(x)
    ax.set_xlim(0.75, 3.25)
    ax.set_ylim(0.031, 0.0565)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    _annotate_source(ax,
        "The same quantity's corrected p. It survives in realization 2 and fails in 1 and 3. Exactly one of the eight S6 tests is affected, and it is the one ledger A9 withdraws on the independent ground that it fails donor replication with the opposite sign.", width=46)

    ax = axes[2]
    names = list(SCHEMES)
    cols = [VERM, GREEN, BLUE]
    ypos = np.arange(len(names))[::-1]
    for yv, n, c in zip(ypos, names, cols):
        ax.barh(yv, changed[n], height=0.5, color=c, zorder=3)
        ax.text(changed[n] + 0.14, yv, f"{changed[n]} of {n_loop}",
                va="center", fontsize=6.4, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels([n.replace("\n", " ") for n in names], fontsize=6.2)
    ax.set_xlim(0, n_loop + 0.9)
    ax.set_xticks(range(0, n_loop + 1, 2))
    ax.set_xlabel("modules whose null draws changed")
    ax.set_title("c   one module becomes ineligible", loc="left", pad=7)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _annotate_source(ax,
        "Computed. A six-module loop in which module 3 becomes ineligible (len(idx) < 3), as a gene-set revision does. Its draws disappear, so under the threaded generator every module after it shifts. Adding a NEW ineligible module is harmless in every scheme: it is skipped before the generator is touched. --verify-determinism cannot see this axis.", width=46)

    save_fig(fig, outdir, "figE1_ordering_dependence")


# ----------------------------------------------------------------------------- #
# FIG E2 -- the spread is a property of settings
# ----------------------------------------------------------------------------- #
def fig_e2(outdir: Path) -> None:
    print("FIG E2  Monte Carlo spread against run settings")
    P = PROVENANCE
    items = [
        ("bulk, 50 draws\n(archived v2)",  P["sd_bulk_50"],   P["eff_bulk"], 50,   VERM),
        ("bulk, 1000 draws\n(run of record)", P["sd_bulk_1000"], P["eff_bulk"], 1000, BLUE),
        ("LuCA matched\n(canonical)",      P["sd_luca"],      P["eff_luca"], 1000, GREEN),
    ]

    rows = []
    for label, sd, eff, draws, _ in items:
        frac = 100 * sd.value / abs(eff.value)
        rows.append({
            "analysis": label.replace("\n", " "), "obs_draws": draws,
            "effect_scale_sd": sd.value, "reference_effect": eff.value,
            "sd_as_pct_of_effect": round(frac, 3),
            "sd_source": sd.source, "effect_source": eff.source,
            "note": sd.note,
        })
    write_csv(outdir / "figE2_mc_spread_by_settings.csv", rows,
              ["analysis", "obs_draws", "effect_scale_sd", "reference_effect",
               "sd_as_pct_of_effect", "sd_source", "effect_source", "note"])

    fig, axes = plt.subplots(1, 2, figsize=(178 * MM, 70 * MM))
    fig.subplots_adjust(left=0.17, right=0.975, top=0.89, bottom=0.54, wspace=0.60)

    ax = axes[0]
    y = np.arange(len(items))[::-1]
    # Dots, not bars. The axis is logarithmic, so there is no zero for a bar
    # length to encode magnitude from; a bar here would assert a ratio its left
    # edge chose arbitrarily.
    for yi, (label, sd, _e, _d, col) in zip(y, items):
        ax.plot([sd.value], [yi], "o", color=col, ms=7, zorder=3, clip_on=False)
        ax.text(sd.value * 1.13, yi, f"{sd.value:g}", va="center",
                fontsize=6.4, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([i[0] for i in items], fontsize=6.2)
    ax.set_xscale("log")
    ax.set_xlim(2.6e-3, 5.2e-2)
    # Explicit decade-free ticks: matplotlib's log minor labels overlap at
    # this span and render as a smear.
    ax.set_xticks([0.003, 0.006, 0.012, 0.025, 0.05])
    ax.set_xticklabels(["0.003", "0.006", "0.012", "0.025", "0.05"])
    ax.minorticks_off()
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.set_xlabel("measured effect-scale MC standard deviation")
    ax.set_title("a   spread tracks the settings", loc="left", pad=7)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _annotate_source(ax,
        "Log axis, so position encodes magnitude and no bar is drawn: the two bulk values differ 4.3-fold on --obs-draws alone, at identical module, cohort and null-pool settings. Sources: v3-run-of-record.md §1; mc-threshold-scan.md §2.", dy=-0.44, width=58)

    ax = axes[1]
    fracs = [100 * sd.value / abs(eff.value) for _l, sd, eff, _d, _c in items]
    cols = [i[4] for i in items]
    ax.axhspan(4, 6, color=INK_MUTED, alpha=0.13, zorder=1)
    ax.text(1.0, 7.05, "withdrawn “4–6% of |effect|” rule", fontsize=5.8,
            color=INK_MUTED, va="center", ha="center")
    for xi, (f, c) in enumerate(zip(fracs, cols)):
        ax.plot([xi], [f], "o", color=c, ms=6, zorder=3, clip_on=False)
        ax.annotate(f"{f:.1f}%", (xi, f), textcoords="offset points",
                    xytext=(0, -15 if f > 4 else 11), ha="center", fontsize=6.2, color=INK)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([i[0] for i in items], fontsize=6.2)
    ax.set_xlim(-0.45, 2.38)
    ax.set_ylim(0, 7.8)
    ax.set_ylabel("MC SD as % of |effect|")
    ax.set_title("b   it is not a constant fraction of effect", loc="left", pad=7)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    _annotate_source(ax, "The two figures the withdrawn rule was built from (3.5% and 5.4%) were measured at different --obs-draws. At matched settings the bulk value is 0.8%. No points are fitted; the band is the claim, not the data.", dy=-0.44, width=58)

    save_fig(fig, outdir, "figE2_mc_spread_by_settings")


# ----------------------------------------------------------------------------- #
# FIG E3 -- the binomial MC SE of an empirical p
# ----------------------------------------------------------------------------- #
def fig_e3(outdir: Path) -> None:
    print("FIG E3  binomial MC standard error of an empirical p")
    P = PROVENANCE
    marks = [
        ("GRIA1, TCGA-LUAD",             "p_gria1_tcga_luad",    N_NULL_PER_GENE, 0.05, BLUE),
        ("LuCA-all NRP_receptor",        "p_luca_all_receptor",  N_NULL_MODULE,   0.05, BLUE),
        ("CPTAC-LSCC NRP_neurotrophic",  "p_cptac_lscc_neuro",   N_NULL_MODULE,   0.05, GREEN),
        ("TCGA-LUSC NRP_neurotrophic",   "p_tcga_lusc_neuro",    N_NULL_MODULE,   0.05, GREEN),
        ("CPTAC-LUAD negative control",  "p_cptac_luad_negctrl", N_NULL_MODULE,   0.05, VERM),
        ("TCGA-LUSC NRP_receptor",       "p_tcga_lusc_receptor", N_NULL_MODULE,   0.05, VERM),
        ("LuCA-all NRP_neurotrophic",    "p_luca_all_neuro",     N_NULL_MODULE,   0.05, VERM),
    ]

    def se(p: float, n: int) -> float:
        return float(np.sqrt(p * (1.0 - p) / n))

    # The normal-approximation binomial SE is only meaningful away from the
    # instrument's resolution floor. At an exceedance count of 1 -- which is what
    # p = 1/(n_null+1) is -- it returns a margin of ~49 SE, an artefact of
    # evaluating a normal approximation at a boundary count, not a measurement.
    # Such rows are reported with the count and no margin.
    MIN_EXCEEDANCE = 5

    rows = []
    for label, key, n, thr, _c in marks:
        t = P[key]
        s = se(t.value, n)
        k = round(t.value * n)
        floored = k < MIN_EXCEEDANCE
        rows.append({
            "analysis": label, "empirical_p": t.value, "n_null": n,
            "binomial_mc_se": "" if floored else round(s, 6),
            "threshold": thr,
            "margin_in_se": "" if floored else round(abs(t.value - thr) / s, 2),
            "exceedance_count": k,
            "at_resolution_floor": floored,
            "source": t.source,
            "note": (t.note + "; p at the 1/(n_null+1) floor, binomial SE not "
                     "applicable at this count") if floored else t.note,
        })
    write_csv(outdir / "figE3_binomial_mc_se.csv", rows,
              ["analysis", "empirical_p", "n_null", "binomial_mc_se", "threshold",
               "margin_in_se", "exceedance_count", "at_resolution_floor",
               "source", "note"])
    plot_rows = [r for r in rows if not r["at_resolution_floor"]]
    floor_rows = [r for r in rows if r["at_resolution_floor"]]

    fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 74 * MM),
                             gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=0.095, right=0.975, top=0.89, bottom=0.54, wspace=0.95)

    ax = axes[0]
    grid = np.linspace(1e-4, 0.5, 600)
    for n, col, ls in ((N_NULL_PER_GENE, GREEN, (0, (4, 2))),
                       (N_NULL_MODULE, BLUE, "-")):
        ax.plot(grid, [se(p, n) for p in grid], color=col, ls=ls,
                label=f"$n_{{\\mathrm{{null}}}}$ = {n}", zorder=3)
    ax.axvline(0.05, color=INK_MUTED, lw=0.7, ls=(0, (1, 2)), zorder=1)
    ax.text(0.057, 0.0008, "0.05", fontsize=5.8, color=INK_MUTED)
    ax.set_xlabel("empirical $p$")
    ax.set_ylabel("$\\sqrt{p(1-p)/n_{\\mathrm{null}}}$")
    ax.set_title("a   closed form, no re-runs", loc="left", pad=7)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 1.0))
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    _annotate_source(ax,
        "Computed. Exact for the null-draw component of the empirical p, and free: no re-runs. It does not cover the estimator's own spread, which is the quantity FIG E2 measures (ledger C14, C17 rule 1).",
        dy=-0.40, width=62)

    ax = axes[1]
    colmap = {label: col for label, _k, _n, _t, col in marks}
    y = np.arange(len(plot_rows))[::-1]
    for yi, r in zip(y, plot_rows):
        m = r["margin_in_se"]
        ax.barh(yi, m, height=0.5, color=colmap[r["analysis"]], zorder=3)
        ax.text(m + 0.18, yi, f"{m:.2f}", va="center", fontsize=6.2, color=INK)
    ax.axvline(3.0, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=4)
    ax.text(3.1, -0.85, "3 SE", fontsize=5.8, color=INK, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([r["analysis"] for r in plot_rows], fontsize=6.0)
    ax.set_xlabel("margin from $p$ = 0.05, in binomial SE")
    ax.set_title("b   each result against its own SE", loc="left", pad=7)
    ax.set_xlim(0, max(r["margin_in_se"] for r in plot_rows) * 1.18)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(-1.3, len(plot_rows) - 0.3)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    note = ("Blue: significant and retained. Green: the squamous pair straddling "
            "0.05 at 1.31 and 0.20 SE — the project's weakest margins, and weaker "
            "than the ledger's stale “3.0–3.4 SE”, computed on archived v2 values. "
            "Vermillion: non-significant, retained as such. Colour marks "
            "disposition and is repeated in the axis labels and in the CSV.")
    if floor_rows:
        note += ("\nNot shown: " + "; ".join(
            f"{r['analysis']}, p at the 1/{r['n_null']+1} floor "
            f"({r['exceedance_count']} exceedance) — the normal-approximation "
            "binomial SE is not applicable at that count." for r in floor_rows))
    _annotate_source(ax, note, dy=-0.40, width=59)

    save_fig(fig, outdir, "figE3_binomial_mc_se")


# ----------------------------------------------------------------------------- #
# FIG E4 -- the design tension, and the five tests
# ----------------------------------------------------------------------------- #
def fig_e4(outdir: Path) -> None:
    print("FIG E4  stream sharing under three seeding schemes")
    analyses = build_analyses()
    scheme_names = list(SCHEMES)

    rows, matrix = [], np.zeros((len(REQUIRED_PAIRS), len(scheme_names)), dtype=int)
    for i, (a, b, required, why) in enumerate(REQUIRED_PAIRS):
        for j, name in enumerate(scheme_names):
            got = _share(SCHEMES[name](analyses), a, b)
            matrix[i, j] = 1 if got == required else 0
            rows.append({
                "pair": f"{a} vs {b}", "requirement": why,
                "required_share": required, "scheme": name.replace("\n", " "),
                "observed_share": got, "correct": got == required,
                "source": "computed by this script",
            })

    tests, test_rows = {}, []
    for name, fn in SCHEMES.items():
        t1t2 = test_ordering_invariance(fn)
        t3 = _share(fn(analyses), "grid primary", "grid negative control")
        t4 = _share(fn(analyses), "receptor module", "receptor minus GRIA1")
        t5 = test_pool_sensitivity(fn)
        tests[name] = [t1t2, t1t2, t3, t4, t5]
        for k, (lab, res) in enumerate(zip(
                ["1 reorder modules", "2a a module drops out",
                 "3 primary/neg-control pairing", "4 module/leave-one-out reference",
                 "5 pool definition changes stream"], tests[name]), start=1):
            test_rows.append({"scheme": name.replace("\n", " "), "test": lab,
                              "passes": res, "source": "computed by this script"})

    write_csv(outdir / "figE4_stream_sharing.csv", rows,
              ["pair", "requirement", "required_share", "scheme",
               "observed_share", "correct", "source"])
    write_csv(outdir / "figE4_e4_tests.csv", test_rows,
              ["scheme", "test", "passes", "source"])

    # Short row labels carrying the requirement direction. The long names stay in
    # the CSV; a figure that needs its own key is a figure that failed.
    PAIR_LABEL = {
        ("grid primary", "grid negative control"): "primary / negative control",
        ("receptor module", "receptor minus GRIA1"): "module / leave-one-out",
        ("ARTN (bin 3)", "GRIA1 (bin 3)"): "two genes, one expression bin",
        ("TCGA-LUAD receptor", "TCGA-LUAD axon_guidance"): "two modules, one cohort",
        ("TCGA-LUAD receptor", "CPTAC-LUAD receptor"): "one module, two cohorts",
    }
    row_labels = [
        f"{PAIR_LABEL[(a, b)]}\n{'must share' if req else 'must not share'}"
        for a, b, req, _w in REQUIRED_PAIRS
    ]

    fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 76 * MM),
                             gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=0.20, right=0.985, top=0.90, bottom=0.46, wspace=0.62)

    # Two-state cells: correct / incorrect. Shape and a glyph carry the state as
    # well as colour, so the panel survives greyscale and CVD.
    def grid_panel(ax, data, rowlabels, collabels, title, pos_col):
        n_r, n_c = data.shape
        for i in range(n_r):
            for j in range(n_c):
                ok = bool(data[i, j])
                ax.add_patch(plt.Rectangle(
                    (j, n_r - 1 - i), 1, 1,
                    facecolor=pos_col if ok else "#ffffff",
                    edgecolor=INK_MUTED, linewidth=0.5, zorder=2))
                ax.text(j + 0.5, n_r - 1 - i + 0.5, "✓" if ok else "✗",
                        ha="center", va="center", fontsize=8.5, zorder=3,
                        color="#ffffff" if ok else VERM,
                        fontweight="bold" if not ok else "normal")
        ax.set_xlim(0, n_c); ax.set_ylim(0, n_r)
        ax.set_xticks(np.arange(n_c) + 0.5)
        ax.set_xticklabels(collabels, fontsize=6.0)
        ax.set_yticks(np.arange(n_r) + 0.5)
        ax.set_yticklabels(rowlabels[::-1], fontsize=6.0)
        ax.set_title(title, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)

    grid_panel(
        axes[0], matrix, row_labels, scheme_names,
        "a   does each scheme get the sharing right?", BLUE)
    _annotate_source(axes[0],
                     "Computed. ✓ = the scheme's draw-sharing matches\n"
                     "the requirement in the row label. The current\n"
                     "implementation preserves every deliberate pairing\n"
                     "and fails ordering invariance; the naive per-unit\n"
                     "fix inverts exactly that trade.", dy=-0.24)

    tmat = np.array([[1 if v else 0 for v in tests[n]] for n in scheme_names]).T
    grid_panel(
        axes[1], tmat,
        ["1  reorder modules", "2a a module drops out",
         "3  primary / neg-control", "4  module / leave-one-out",
         "5  pool def changes stream"],
        scheme_names, "b   the five required E4 tests", GREEN)
    _annotate_source(axes[1],
                     "Computed, by executing each test. Only comparison-keyed\n"
                     "streams pass all five. Tests 1–2 (ordering invariance) and\n"
                     "3–4 (paired comparability) are the two properties that pull\n"
                     "against each other, which is why keying on the analytical\n"
                     "unit cannot satisfy both and keying on the comparison can.", dy=-0.24)

    save_fig(fig, outdir, "figE4_stream_sharing")
    return tests


# ----------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_implementation", type=Path)
    args = ap.parse_args()
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    print(f"writing to {out.resolve()}\n")
    fig_e1(out)
    fig_e2(out)
    fig_e3(out)
    tests = fig_e4(out)

    # Provenance manifest: every transcribed constant with its source, the
    # environment, and what this script deliberately does not draw.
    manifest = {
        "generated_by": Path(__file__).name,
        "master_seed": MASTER_SEED,
        "null_pool_definition": NULL_POOL_DEF,
        "n_null": {"module_level": N_NULL_MODULE, "per_gene": N_NULL_PER_GENE},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "palette": {
            "colors": [BLUE, GREEN, VERM, PURPLE],
            "validated_with": "dataviz validate_palette.js --mode light",
            "result": "all checks pass; CVD worst adjacent dE 11.0 deutan / 8.6 tritan",
        },
        "transcribed_constants": {
            k: {"value": v.value, "source": v.source, "note": v.note}
            for k, v in PROVENANCE.items()
        },
        "computed_panels": ["E1c", "E3a", "E3b", "E4a", "E4b"],
        "e4_test_results": {
            n.replace("\n", " "): dict(zip(
                ["t1_reorder", "t2_ineligible", "t3_pairing",
                 "t4_loo_reference", "t5_pool_definition"], map(bool, v)))
            for n, v in tests.items()
        },
        "not_drawn_data_unavailable": UNAVAILABLE,
    }
    (out / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  data  {out / 'provenance.json'}")

    # Fail loudly if E4 does not satisfy its own specification. A figure asserting
    # that the design works is worthless if the assertion is not checked.
    e4 = tests["E4\n(comparison-keyed)"]
    if not all(e4):
        print("\nFAIL: comparison-keyed scheme does not pass all five tests", file=sys.stderr)
        return 1

    print("\nE4 passes all five tests. Panels not drawn for want of data:")
    for u in UNAVAILABLE:
        print(f"  - {u}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
