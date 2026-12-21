#!/usr/bin/env python3
"""Draw the figures for Analysis 1 (spatial) and Analysis 2 (DR).

Reads ONLY the CSVs the two pipelines wrote. It computes no statistic, so a
figure can never disagree with the result it depicts, and every panel has a
machine-readable source file sitting beside it.

    python3 -I make_figures.py --spatial results/spatial_v1
    python3 -I make_figures.py --dr results/dr_v1
    python3 -I make_figures.py --selftest

Figures
  S2/S3  per-section spatial maps of the receptor core and the signatures
  S5     donor-level Moran's I per signature, with the control gate marked
  S6     paired precursor -> invasive, one line per donor
  M1     PCA variance explained
  M4     clustering stability against resolution
  M7     signature coherence in PCA space
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.colorbar
import matplotlib.pyplot as plt   # noqa: E402

plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "savefig.dpi": 300})


# --------------------------------------------------------------------------- #
# Shared presentation, used by BOTH the spatial and the DR figures so that a
# colour means the same thing in every panel of every figure.
# --------------------------------------------------------------------------- #
SIGNATURE_LABEL = {
    "NRP_receptor": "NRP receptor",
    "NRP_axon_guidance": "NRP axon guidance",
    "NRP_neurotrophic": "NRP neurotrophic",
    "humoral_cachexia": "humoral cachexia",
    "CTRL_proliferation": "proliferation (+ ctrl)",
    "CTRL_olfactory": "olfactory (− ctrl)",
}

# Tissue state -- ONE vocabulary spanning both series, because they name the
# same axis differently and a shared figure set must not imply they are
# unrelated:
#
#   GSE307534 Visium   aah / ais / mia / luad      (lesion stage)
#   LuCA scRNA         normal_adjacent / tumor_primary / tumor_metastasis
#
# `tumor_primary` and `luad` are the same biological state -- invasive primary
# lung adenocarcinoma -- so they share a colour deliberately. Non-tumour
# states are grey-blue, precursors warm, invasive dark red, disseminated
# purple. Ordered non-tumour -> precursor -> invasive -> disseminated.
CONDITION_ORDER = ["normal", "normal_adjacent", "aah", "ais", "mia",
                   "luad", "tumor_primary", "tumor_metastasis", "effusion"]
CONDITION_COLORS = {
    "normal":           "#9e9e9e",
    "normal_adjacent":  "#6baed6",
    "aah":              "#fdd49e",
    "ais":              "#fc8d59",
    "mia":              "#e34a33",
    "luad":             "#7f0000",
    "tumor_primary":    "#7f0000",
    "tumor_metastasis": "#6a51a3",
    "effusion":         "#bcbddc",
}
CONDITION_LABEL = {
    "normal":           "normal",
    "normal_adjacent":  "normal (adjacent)",
    "aah":              "AAH (precursor)",
    "ais":              "AIS (precursor)",
    "mia":              "MIA (precursor)",
    "luad":             "LUAD (invasive)",
    "tumor_primary":    "primary tumour",
    "tumor_metastasis": "metastasis",
    "effusion":         "effusion",
}
# Distinct fallbacks for values outside the vocabulary. The first version of
# this palette returned ONE default colour for every unmapped value, which
# silently rendered `normal_adjacent` and `tumor_primary` identically and made
# the origin panel look uncoloured. An unmapped level must never collide with
# another unmapped level.
_FALLBACK = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
             "#8c564b", "#e377c2", "#17becf"]


def _key(c: str) -> str:
    return str(c).strip().lower().rstrip("1")


def condition_label(c: str) -> str:
    return CONDITION_LABEL.get(_key(c), str(c))


def condition_rank(c: str) -> int:
    k = _key(c)
    return CONDITION_ORDER.index(k) if k in CONDITION_ORDER else 99


def stage_palette(levels) -> dict:
    """level -> colour, canonical where known and DISTINCT where not."""
    out, n = {}, 0
    for lv in levels:
        k = _key(lv)
        if k in CONDITION_COLORS:
            out[lv] = CONDITION_COLORS[k]
        else:
            out[lv] = _FALLBACK[n % len(_FALLBACK)]
            n += 1
    return out


def condition_color(c: str) -> str:
    return CONDITION_COLORS.get(_key(c), "#4d4d4d")


def read_section_meta(root: Path) -> dict:
    """gsm -> {donor, condition}, from the run's own QC output.

    Falls back to the inventory manifest, then to parsing the section file
    name, so a missing or differently-named column degrades the labelling
    rather than silently producing blank metadata.
    """
    meta = {}
    qc = root / "source_data" / "S0_qc.csv"
    rows = read(qc)
    if not rows:
        print(f"  [note] {qc.name} not found or empty")
    for r in rows:
        key = r.get("gsm") or r.get("section") or r.get("GSM") or ""
        if key:
            meta[key] = {"donor": r.get("donor", "") or "",
                         "condition": r.get("condition", "") or ""}
    if not any(v["condition"] for v in meta.values()):
        for cand in (root / "section_manifest.csv",
                     root.parent / "inventory" / "section_manifest.csv"):
            mrows = read(cand)
            if mrows:
                print(f"  [note] taking donor/condition from {cand}")
                for r in mrows:
                    key = r.get("section") or r.get("gsm") or ""
                    if key:
                        meta[key] = {"donor": r.get("donor", "") or "",
                                     "condition": r.get("condition", "") or ""}
                break
    return meta


CORE = ["NRP_receptor", "NRP_axon_guidance", "humoral_cachexia",
        "CTRL_proliferation", "CTRL_olfactory"]


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as fh:
        return list(csv.DictReader(fh))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# --------------------------------------------------------------------------- #
def fig_spatial_maps(root: Path, out: Path, max_donors: int = 4,
                     all_sections: bool = False) -> None:
    """S3 -- signature scores in tissue, on ONE shared scale per signature.

    The scale is the point. Computing a colour limit per panel, as the first
    version did, means the same red is a different value in every section and
    the maps cannot be compared with each other at all -- which is the only
    reason to put them side by side. Limits are now pooled across every
    section drawn, and the colourbar is shared down each column.

    Sections are grouped by donor and labelled `p1 · AAH`, matching the
    donor/condition identification used in the DR figures.
    """
    files = sorted((root / "per_section").glob("*_scores.csv"))
    if not files:
        print("  [skip] S3: no per-section score files"); return
    meta = read_section_meta(root)

    recs = []
    for f in files:
        gsm = f.name.split("_")[0]
        m = meta.get(gsm, {})
        donor = m.get("donor") or ""
        cond = m.get("condition") or ""
        if not cond:                       # last resort: the file name itself
            low = f.name.lower()
            for c in CONDITION_ORDER:
                if c in low:
                    cond = c
                    break
        recs.append({"gsm": gsm, "path": f,
                     "donor": donor or gsm, "condition": cond})
    n_known = sum(1 for r in recs if r["condition"])
    if n_known == 0:
        print(f"  [warn] no donor/condition metadata matched any of the "
              f"{len(recs)} sections. Rows will be labelled by GSM and the "
              f"within-donor grouping is unavailable. Check that "
              f"{root/'source_data'/'S0_qc.csv'} has gsm/donor/condition "
              f"columns whose gsm values match the per_section file names.")
    else:
        print(f"  metadata matched for {n_known}/{len(recs)} sections")

    # Choose donors who carry both a precursor and an invasive section, so
    # every row-group is a within-donor comparison rather than a gallery.
    by_donor: dict[str, list] = {}
    for r in recs:
        by_donor.setdefault(r["donor"], []).append(r)
    paired = [d for d, rs in by_donor.items()
              if any(condition_rank(r["condition"]) in (1, 2, 3) for r in rs)
              and any(condition_rank(r["condition"]) == 4 for r in rs)]
    order = sorted(paired, key=lambda d: (len(d), d)) or sorted(by_donor)
    donors = order if all_sections else order[:max_donors]
    chosen = []
    for d in donors:
        for r in sorted(by_donor[d], key=lambda r: condition_rank(r["condition"])):
            chosen.append(r)
    if not chosen:
        print("  [skip] S3: no sections selected"); return

    head = read(chosen[0]["path"])[0]
    sigs = [c for c in CORE if c in head]
    if not sigs:
        print("  [skip] S3: no signature columns"); return

    # load once, and pool for the shared scale
    data = {}
    pool = {sg: [] for sg in sigs}
    for r in chosen:
        rows = read(r["path"])
        x = np.array([num(d["x"]) for d in rows])
        y = np.array([num(d["y"]) for d in rows])
        vals = {sg: np.array([num(d[sg]) for d in rows]) for sg in sigs}
        data[r["gsm"]] = (x, y, vals)
        for sg in sigs:
            v = vals[sg]
            pool[sg].append(v[np.isfinite(v)])
    limits = {}
    for sg in sigs:
        allv = np.concatenate(pool[sg]) if pool[sg] else np.array([0.0])
        limits[sg] = float(np.nanpercentile(np.abs(allv), 99)) or 1.0

    nrow, ncol = len(chosen), len(sigs)
    fig = plt.figure(figsize=(1.62 * ncol + 1.5, 1.62 * nrow + 1.5))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1] * nrow + [0.12],
                          hspace=0.08, wspace=0.06,
                          left=0.13, right=0.98, top=0.90, bottom=0.07)

    for i, r in enumerate(chosen):
        x, y, vals = data[r["gsm"]]
        for j, sg in enumerate(sigs):
            ax = fig.add_subplot(gs[i, j])
            v = vals[sg]
            ok = np.isfinite(v)
            if ok.sum():
                ax.scatter(x[ok], y[ok], c=v[ok], s=1.1, cmap="RdBu_r",
                           vmin=-limits[sg], vmax=limits[sg],
                           linewidths=0, rasterized=True)
            else:
                ax.text(0.5, 0.5, "not scoreable", ha="center", va="center",
                        transform=ax.transAxes, fontsize=5, color="grey")
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
            ax.invert_yaxis()
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(SIGNATURE_LABEL.get(sg, sg), fontsize=6.5, pad=4)
            if j == 0:
                ax.set_ylabel(f"{r['donor']}\n{condition_label(r['condition'])}",
                              fontsize=5.5, rotation=0, ha="right", va="center",
                              labelpad=20)
                # stage chip, so the row's condition is readable at a glance
                ax.add_patch(plt.Rectangle(
                    (-0.085, 0.18), 0.045, 0.64, transform=ax.transAxes,
                    clip_on=False, facecolor=condition_color(r["condition"]),
                    edgecolor="none"))

    # one shared colourbar per signature column
    for j, sg in enumerate(sigs):
        cax = fig.add_subplot(gs[nrow, j])
        # inset the bar inside its column so adjacent end-labels cannot collide
        bb = cax.get_position()
        cax.set_position([bb.x0 + bb.width * 0.18, bb.y0,
                          bb.width * 0.64, bb.height])
        norm = matplotlib.colors.Normalize(-limits[sg], limits[sg])
        cb = matplotlib.colorbar.ColorbarBase(
            cax, cmap=plt.get_cmap("RdBu_r"), norm=norm, orientation="horizontal")
        cb.set_ticks([-limits[sg], 0, limits[sg]])
        cb.set_ticklabels([f"−{limits[sg]:.2g}", "0", f"{limits[sg]:.2g}"])
        cb.ax.tick_params(labelsize=4.2, length=2, pad=1)
        cb.outline.set_linewidth(0.4)
        cax.set_xlabel("score (shared across sections)", fontsize=4.5, labelpad=1)

    seen = sorted({r["condition"] for r in chosen if r["condition"]},
                  key=lambda v: (condition_rank(v), str(v)))
    pal = stage_palette(seen)
    handles = [plt.Line2D([], [], marker="s", ls="", markersize=4,
                          color=pal[c], label=condition_label(c))
               for c in seen]
    if handles:                            # never pass ncol=0 to fig.legend
        fig.legend(handles=handles, loc="upper right",
                   bbox_to_anchor=(0.99, 0.985), fontsize=5, frameon=False,
                   ncol=max(1, len(handles)), title="lesion stage",
                   title_fontsize=5.5, handletextpad=0.3, columnspacing=0.9)
    fig.suptitle(
        f"Signature scores in tissue — {len(chosen)} sections from "
        f"{len(donors)} donors, grouped within donor\n"
        "DISPLAY ONLY: each signature is on one shared scale across all "
        "sections; the inference is S5 (coherence) and S6 (progression).",
        fontsize=7, y=0.975)
    fig.savefig(out / "figS3_signature_maps.pdf")
    plt.close(fig)
    print(f"  wrote {out/'figS3_signature_maps.pdf'}  "
          f"({len(chosen)} sections, {len(donors)} donors, shared scales)")


def fig_coherence(root: Path, out: Path) -> None:
    """S5 -- donor-level Moran's I, with the negative-control gate drawn."""
    rows = [r for r in read(root / "source_data" / "S5_coherence.csv")
            if np.isfinite(num(r.get("mean_morans_i")))]
    if not rows:
        print("  [skip] S5: no coherence rows"); return
    names = [r["signature"] for r in rows]
    vals = [num(r["mean_morans_i"]) for r in rows]
    ps = [num(r.get("p_donor_perm")) for r in rows]
    cols = ["0.35" if not n.startswith("CTRL") else "0.75" for n in names]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    yy = np.arange(len(names))
    ax.barh(yy, vals, color=cols, height=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.axvspan(-0.10, 0.10, color="tab:orange", alpha=0.10, zorder=0)
    ax.set_ylim(-1.0, len(names) - 0.4)
    ax.text(0.0, -0.85, "negative-control gate  |I| ≤ 0.10",
            fontsize=5.5, color="tab:orange", ha="center", va="center")
    for i, (v, p) in enumerate(zip(vals, ps)):
        if np.isfinite(p):
            ax.text(v + (0.01 if v >= 0 else -0.01), i, f"p={p:.3f}",
                    va="center", ha="left" if v >= 0 else "right", fontsize=5.5)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("donor-level mean Moran's I", fontsize=7)
    ax.set_title("Spatial coherence of the gated signatures", fontsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "figS5_coherence.pdf")
    plt.close(fig)
    print(f"  wrote {out/'figS5_coherence.pdf'}")


def fig_progression(root: Path, out: Path) -> None:
    """S6 -- one line per donor, precursor to invasive."""
    rows = read(root / "source_data" / "S6_progression.csv")
    if not rows:
        print("  [skip] S6: no progression rows"); return
    a = np.array([num(r["precursor_i"]) for r in rows])
    b = np.array([num(r["invasive_i"]) for r in rows])
    fig, ax = plt.subplots(figsize=(2.5, 2.8))
    for i in range(len(a)):
        ax.plot([0, 1], [a[i], b[i]], "-", color="0.6", lw=0.7, zorder=1)
    ax.scatter(np.zeros_like(a), a, s=14, color="0.25", zorder=2)
    ax.scatter(np.ones_like(b), b, s=14, color="tab:red", zorder=2)
    ax.plot([0, 1], [a.mean(), b.mean()], "-", color="black", lw=1.8, zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["precursor", "invasive"], fontsize=6.5)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("receptor Moran's I", fontsize=7)
    ax.set_title(f"Within-donor progression\n(n = {len(a)} donors)", fontsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "figS6_progression.pdf")
    plt.close(fig)
    print(f"  wrote {out/'figS6_progression.pdf'}  (n={len(a)} donors)")


# --------------------------------------------------------------------------- #
def fig_pca(root: Path, out: Path) -> None:
    rows = read(root / "source_data" / "M1_pca_variance.csv")
    if not rows:
        print("  [skip] M1: no PCA variance file"); return
    pc = [int(num(r["pc"])) for r in rows]
    vr = [num(r["variance_ratio"]) for r in rows]
    cum = [num(r["cumulative"]) for r in rows]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.bar(pc, vr, color="0.4", width=0.8)
    ax.set_xlabel("principal component", fontsize=7)
    ax.set_ylabel("variance explained", fontsize=7)
    ax2 = ax.twinx()
    ax2.plot(pc, cum, color="tab:red", lw=1.2)
    ax2.set_ylabel("cumulative", color="tab:red", fontsize=7)
    ax2.tick_params(axis="y", colors="tab:red")
    ax.set_title("PCA variance structure", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "figM1_pca_variance.pdf")
    plt.close(fig)
    print(f"  wrote {out/'figM1_pca_variance.pdf'}")



def fig_umap(root: Path, out: Path, max_points: int = 60000) -> None:
    """M2 -- faceted embedding. DISPLAY ONLY; every statistic is from PCA space."""
    rows = read(root / "source_data" / "M2_embedding.csv")
    if not rows:
        print("  [skip] M2: no embedding file"); return
    head = rows[0]
    key = "umap" if "umap1" in head else ("tsne" if "tsne1" in head else None)
    if key is None:
        print("  [skip] M2: no umap/tsne columns"); return

    rng = np.random.default_rng(0)
    if len(rows) > max_points:                 # plot-only thinning
        rows = [rows[i] for i in sorted(rng.choice(len(rows), max_points, False))]
    x = np.array([num(r[f"{key}1"]) for r in rows])
    y = np.array([num(r[f"{key}2"]) for r in rows])
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    rows = [r for r, g in zip(rows, good) if g]

    cats = [c for c in ("cell_type_major", "origin", "dataset") if c in head]
    sigs = [c for c in CORE if c in head]
    panels = len(cats) + len(sigs)
    ncol = 3
    nrow = int(np.ceil(panels / ncol))
    max_levels = max((len({r[c] for r in rows}) for c in cats), default=0)
    extra = 0.10 * np.ceil(max_levels / 3) if max_levels > 10 else 0.6
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(3.2 * ncol, (2.9 + extra) * nrow),
                             squeeze=False)

    def style(ax, title):
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=7)
        for sp in ax.spines.values():
            sp.set_visible(False)

    i = 0
    for c in cats:
        ax = axes[i // ncol][i % ncol]; i += 1
        vals = np.array([r[c] for r in rows])
        levels = sorted(set(vals))
        # origin/condition uses the shared stage palette so that a colour
        # means the same thing in the DR and the spatial figures
        stage_like = c in ("origin", "origin_fine", "condition")
        if stage_like:
            levels = sorted(levels, key=lambda v: (condition_rank(v), str(v)))
            pal = stage_palette(levels)
        cmap = plt.get_cmap("tab20" if len(levels) > 10 else "tab10")
        for j, lv in enumerate(levels):
            m = vals == lv
            col = pal[lv] if stage_like else cmap(j % cmap.N)
            lab = condition_label(lv) if stage_like else str(lv)
            ax.scatter(x[m], y[m], s=0.6, color=col,
                       linewidths=0, rasterized=True, label=lab)
        style(ax, f"{c}  ({len(levels)} levels)")
        # Every level gets a legend entry. A panel labelled only "24 levels"
        # is unreadable as a figure: the colours are the information.
        ncol_leg = 1 if len(levels) <= 10 else (2 if len(levels) <= 20 else 3)
        ax.legend(markerscale=7, fontsize=4.2, frameon=False,
                  ncol=ncol_leg, handletextpad=0.15, columnspacing=0.6,
                  labelspacing=0.25, borderpad=0.1,
                  loc="upper center", bbox_to_anchor=(0.5, -0.02))
    for sgn in sigs:
        ax = axes[i // ncol][i % ncol]; i += 1
        v = np.array([num(r[sgn]) for r in rows])
        ok = np.isfinite(v)
        if ok.sum():
            lim = np.nanpercentile(np.abs(v[ok]), 98) or 1.0
            sc = ax.scatter(x[ok], y[ok], c=v[ok], s=0.6, cmap="RdBu_r",
                            vmin=-lim, vmax=lim, linewidths=0, rasterized=True)
            cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
            cb.ax.tick_params(labelsize=5)
        else:
            ax.text(0.5, 0.5, "not scoreable", ha="center", va="center",
                    transform=ax.transAxes, fontsize=6, color="grey")
        style(ax, sgn)
    for j in range(i, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")

    fig.suptitle(
        f"{key.upper()} of the LuCA core release — DIAGNOSTIC DISPLAY ONLY.\n"
        "Neither UMAP nor t-SNE preserves density or distance; every statistic "
        "is computed in PCA space.", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / f"figM2_{key}.pdf")
    plt.close(fig)
    print(f"  wrote {out / f'figM2_{key}.pdf'}  ({len(rows):,} points, {panels} panels)")



def fig_markers(root: Path, out: Path) -> None:
    """M8 -- canonical marker dot plot: size = fraction expressing, colour = mean."""
    rows = [r for r in read(root / "source_data" / "M8_markers.csv")
            if r.get("mean_expression") not in (None, "")]
    if not rows:
        print("  [skip] M8: no marker file"); return
    types = sorted({r["cell_type"] for r in rows})
    marks: list[str] = []
    for r in rows:                       # preserve first-seen order per type
        if r["marker"] not in marks:
            marks.append(r["marker"])
    ti = {t: i for i, t in enumerate(types)}
    mi = {m: i for i, m in enumerate(marks)}

    mean = np.full((len(types), len(marks)), np.nan)
    frac = np.zeros_like(mean)
    for r in rows:
        i, j = ti[r["cell_type"]], mi[r["marker"]]
        mean[i, j] = num(r["mean_expression"])
        frac[i, j] = num(r["fraction_expressing"])
    # scale each marker column to its own max, so one high-expressing gene
    # does not flatten the rest of the plot
    with np.errstate(invalid="ignore"):
        col_max = np.nanmax(mean, axis=0)
        col_max[~np.isfinite(col_max) | (col_max == 0)] = 1.0
        scaled = mean / col_max

    fig, ax = plt.subplots(figsize=(0.22 * len(marks) + 3.2,
                                    0.24 * len(types) + 1.8))
    ys, xs, ss, cs = [], [], [], []
    for i in range(len(types)):
        for j in range(len(marks)):
            if np.isfinite(scaled[i, j]):
                ys.append(i); xs.append(j)
                ss.append(4 + 60 * frac[i, j]); cs.append(scaled[i, j])
    sc = ax.scatter(xs, ys, s=ss, c=cs, cmap="Reds", vmin=0, vmax=1,
                    linewidths=0.2, edgecolors="0.5")
    ax.set_xticks(range(len(marks)))
    ax.set_xticklabels(marks, rotation=90, fontsize=4.5)
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels(types, fontsize=5)
    ax.set_xlim(-0.8, len(marks) - 0.2); ax.set_ylim(-0.8, len(types) - 0.2)
    ax.invert_yaxis()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.grid(color="0.92", lw=0.4)
    ax.set_axisbelow(True)
    cb = fig.colorbar(sc, ax=ax, fraction=0.02, pad=0.02)
    cb.set_label("mean expression\n(scaled per marker)", fontsize=5)
    cb.ax.tick_params(labelsize=4.5)
    for f, lab in ((0.25, "25%"), (0.5, "50%"), (1.0, "100%")):
        ax.scatter([], [], s=4 + 60 * f, c="0.5", label=lab)
    ax.legend(title="fraction\nexpressing", title_fontsize=4.5, fontsize=4.5,
              frameon=False, loc="upper left", bbox_to_anchor=(1.20, 1.0),
              labelspacing=1.1, borderpad=0.3)
    ax.set_title("Canonical markers by cell_type_major\n"
                 "(checks the atlas's inherited labels; does not re-assign them)",
                 fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "figM8_markers.pdf")
    plt.close(fig)
    print(f"  wrote {out/'figM8_markers.pdf'}  "
          f"({len(types)} cell types x {len(marks)} markers)")


def fig_ladder(root: Path, out: Path) -> None:
    rows = read(root / "source_data" / "M4_resolution_ladder.csv")
    if not rows:
        print("  [skip] M4: no ladder file"); return
    rung = [num(r["rung"]) for r in rows]
    nclu = [num(r["n_clusters"]) for r in rows]
    ari = [num(r["bootstrap_ari_mean"]) for r in rows]
    sil = [num(r.get("silhouette_pca")) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.2))
    axes[0].plot(rung, ari, "o-", color="0.25", ms=3.5, lw=1.0)
    axes[0].axhline(0.8, color="tab:orange", ls="--", lw=0.7)
    axes[0].text(rung[0], 0.81, "stable", fontsize=5.5, color="tab:orange")
    axes[0].set_xlabel("resolution / k", fontsize=7)
    axes[0].set_ylabel("bootstrap ARI", fontsize=7)
    axes[0].set_title("Clustering stability", fontsize=7.5)
    axes[1].plot(nclu, sil, "o-", color="0.25", ms=3.5, lw=1.0)
    axes[1].set_xlabel("number of clusters", fontsize=7)
    axes[1].set_ylabel("silhouette (PCA space)", fontsize=7)
    axes[1].set_title("Separation", fontsize=7.5)
    for ax in axes:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "figM4_resolution_ladder.pdf")
    plt.close(fig)
    print(f"  wrote {out/'figM4_resolution_ladder.pdf'}")


def fig_sig_coherence(root: Path, out: Path) -> None:
    rows = [r for r in read(root / "source_data" / "M7_signature_coherence.csv")
            if np.isfinite(num(r.get("rho")))]
    if not rows:
        print("  [skip] M7: no coherence file"); return
    names = [r["signature"] for r in rows]
    rho = [num(r["rho"]) for r in rows]
    cols = ["0.35" if not n.startswith("CTRL") else "0.75" for n in names]
    fig, ax = plt.subplots(figsize=(4.0, 2.2))
    ax.barh(np.arange(len(names)), rho, color=cols, height=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(np.arange(len(names))); ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("neighbour-score correlation in PCA space", fontsize=7)
    ax.set_title("Do gated signatures occupy coherent structure?", fontsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "figM7_signature_coherence.pdf")
    plt.close(fig)
    print(f"  wrote {out/'figM7_signature_coherence.pdf'}")


# --------------------------------------------------------------------------- #
def selftest() -> int:
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(3)
    sp = tmp / "spatial"; (sp / "per_section").mkdir(parents=True)
    (sp / "source_data").mkdir(parents=True)
    with (sp / "source_data" / "S0_qc.csv").open("w") as fh:
        fh.write("gsm,donor,condition,n_spots_raw,n_spots_kept,mt_features_available\n")
        for g, d, c in (("GSM1", "p1", "ais"), ("GSM2", "p1", "luad"),
                        ("GSM3", "p2", "aah"), ("GSM4", "p2", "luad")):
            fh.write(f"{g},{d},{c},9000,8500,True\n")
    hdr = ["spot", "x", "y", "total_counts", "n_genes"] + CORE
    for g in ("GSM1", "GSM2", "GSM3", "GSM4"):
        with (sp / "per_section" / f"{g}_scores.csv").open("w") as fh:
            fh.write(",".join(hdr) + "\n")
            for i in range(400):
                x, y = i % 20, i // 20
                fh.write(",".join(map(str, [f"b{i}", x, y, 3000, 900,
                                            x / 20, *rng.normal(0, .3, 4)])) + "\n")
    with (sp / "source_data" / "S5_coherence.csv").open("w") as fh:
        fh.write("signature,n_donors,mean_morans_i,p_donor_perm,exceedance_count,n_perm,note\n")
        for n, v, p in [("NRP_receptor", 0.42, 0.004), ("NRP_axon_guidance", 0.05, 0.31),
                        ("humoral_cachexia", 0.02, 0.6), ("CTRL_proliferation", 0.12, 0.09),
                        ("CTRL_olfactory", -0.01, 0.8)]:
            fh.write(f"{n},24,{v},{p},5,10000,\n")
    with (sp / "source_data" / "S6_progression.csv").open("w") as fh:
        fh.write("donor,precursor_i,invasive_i\n")
        for d in range(24):
            fh.write(f"p{d+1},{0.4+rng.normal(0,.05)},{0.28+rng.normal(0,.05)}\n")

    dr = tmp / "dr"; (dr / "source_data").mkdir(parents=True)
    with (dr / "source_data" / "M1_pca_variance.csv").open("w") as fh:
        fh.write("pc,variance_ratio,cumulative\n")
        c = 0.0
        for i in range(20):
            v = 0.2 * np.exp(-i / 4); c += v
            fh.write(f"{i+1},{v},{c}\n")
    with (dr / "source_data" / "M4_resolution_ladder.csv").open("w") as fh:
        fh.write("rung,n_clusters,bootstrap_ari_mean,bootstrap_ari_sd,adjacent_ari,silhouette_pca\n")
        for k, a, s in [(2, .99, .55), (4, .92, .71), (6, .88, .70),
                        (10, .70, .31), (14, .61, .22), (20, .52, .15)]:
            fh.write(f"{k},{k},{a},0.03,0.6,{s}\n")
    with (dr / "source_data" / "M7_signature_coherence.csv").open("w") as fh:
        fh.write("signature,rho,p,exceedance_count,n_perm\n")
        for n, r in [("NRP_receptor", .61), ("NRP_axon_guidance", .18),
                     ("humoral_cachexia", .09), ("CTRL_olfactory", .01)]:
            fh.write(f"{n},{r},0.002,3,2000\n")

    with (dr / "source_data" / "M2_embedding.csv").open("w") as fh:
        fh.write("cell,umap1,umap2,cell_type_major,origin,dataset,"
                 + ",".join(CORE) + "\n")
        for i in range(3000):
            g = i % 4
            ux, uy = rng.normal(g * 4, 1), rng.normal((g % 2) * 4, 1)
            fh.write(f"c{i},{ux},{uy},type{g},"
                     f"{'tumor_primary' if i%2 else 'normal_adjacent'},ds{i%3},"
                     + ",".join(f"{ux/8 + rng.normal(0,.2):.4f}" for _ in CORE)
                     + "\n")

    with (dr / "source_data" / "M8_markers.csv").open("w") as fh:
        fh.write("cell_type,marker,n_cells,mean_expression,fraction_expressing,note\n")
        for t, ms in (("B cell", ["MS4A1", "CD79A"]),
                      ("T cell CD8", ["CD3D", "CD8A"]),
                      ("Macrophage", ["CD68", "CD163"])):
            for g in ms:
                fh.write(f"{t},{g},500,{rng.uniform(.5,3):.3f},"
                         f"{rng.uniform(.3,.95):.3f},\n")

    print("\n[palette] shared tissue-state vocabulary")
    luca, vis = ["normal_adjacent", "tumor_primary"], ["aah", "ais", "mia", "luad"]
    pl, pv = stage_palette(luca), stage_palette(vis)
    c1 = pl["normal_adjacent"] != pl["tumor_primary"]
    c2 = stage_palette(["luad", "tumor_primary"])["luad"] == \
        stage_palette(["luad", "tumor_primary"])["tumor_primary"]
    c3 = len(set(stage_palette(["x1", "x2", "x3"]).values())) == 3
    print(f"  [{'ok  ' if c1 else 'FAIL'}] LuCA origin levels are distinguishable")
    print(f"  [{'ok  ' if c2 else 'FAIL'}] luad and tumor_primary share a colour")
    print(f"  [{'ok  ' if c3 else 'FAIL'}] unmapped levels never collide")
    palette_ok = c1 and c2 and c3

    print("spatial figures"); do_spatial(sp)
    print("dr figures"); do_dr(dr)
    made = sorted(p.name for p in tmp.rglob("fig*.pdf"))
    print(f"\n  {len(made)} figures: {made}")
    ok = len(made) == 8 and palette_ok
    print("ALL SELFTESTS PASS" if ok else "SELFTEST FAILED")
    return 0 if ok else 1


def do_spatial(root: Path, max_donors: int = 4,
               all_sections: bool = False) -> None:
    out = root / "figures"; out.mkdir(parents=True, exist_ok=True)
    fig_spatial_maps(root, out, max_donors=max_donors, all_sections=all_sections)
    fig_coherence(root, out); fig_progression(root, out)


def do_dr(root: Path) -> None:
    out = root / "figures"; out.mkdir(parents=True, exist_ok=True)
    fig_pca(root, out); fig_umap(root, out); fig_markers(root, out)
    fig_ladder(root, out); fig_sig_coherence(root, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spatial"); ap.add_argument("--dr")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-donors", type=int, default=4,
                    help="donors shown in figS3 (default 4)")
    ap.add_argument("--all-sections", action="store_true",
                    help="draw every donor; the figure gets very tall")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.spatial and not a.dr:
        ap.error("give --spatial and/or --dr (or --selftest)")
    if a.spatial:
        do_spatial(Path(a.spatial), max_donors=a.max_donors,
                   all_sections=a.all_sections)
    if a.dr:
        do_dr(Path(a.dr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
