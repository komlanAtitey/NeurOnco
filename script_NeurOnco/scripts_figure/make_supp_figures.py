#!/usr/bin/env python3
"""Supplementary figures S1-S9, with source data.

Companion to make_figures.py. Style, palette, panel lettering, output sizes
and the source-data recorder are imported from that script so the main and
supplementary figures cannot drift apart.

WHAT THIS SCRIPT WILL NOT DO. Every panel is built from a file on disk.
Nothing is transcribed from the project record and nothing is hard-coded,
which is the opposite of the CONSTANTS blocks still backing Figures 2, 3
and 5. A figure whose inputs are absent is SKIPPED with a message naming
what it looked for -- it is never drawn from substituted values.

HOW INPUTS ARE FOUND. Filenames across the result directories are not
predictable, so each figure declares the COLUMNS it needs and the script
scans candidate CSVs for the first file that carries them, reading only the
header until one matches. When nothing matches, the skip message lists the
files it inspected and what each was missing, which is usually enough to
either point it at the right file or see that the input does not exist yet.

    python make_supp_figures.py --results results --out figures/supp --list
    python make_supp_figures.py --results results --out figures/supp
    python make_supp_figures.py --results results --inspect
    python make_supp_figures.py --results results --out figures/supp --strict

--inspect prints every CSV under --results with its columns and row count,
and builds nothing. --strict exits non-zero if any requested figure was
skipped, which is what a release run wants; the default builds what is
available and reports the rest.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_figures import (  # noqa: E402
    BLUE, VERM, GREEN, ORANGE, INK, MUTED, FAINT,
    HIST, W1, W2, STEP1_DIR,
    SourceData, set_style, panel, zero_line, save,
)

MODULE_ORDER = ["NRP_neurotrophic", "NRP_axon_guidance", "NRP_receptor",
                "proliferation", "olfactory", "humoral_cachexia"]
COHORT_ORDER = ["TCGA-LUAD", "CPTAC-LUAD", "TCGA-LUSC", "CPTAC-LSCC"]
# The control modules are named in full in every analysis output:
# positive_control_proliferation / negative_control_olfactory. Matching only
# the bare words made S5 skip with "no rows for olfactory, proliferation"
# while stage1/per_cohort.csv carried those rows all along.
CONTROL_MODULES = {"proliferation", "olfactory",
                   "positive_control_proliferation",
                   "negative_control_olfactory"}

# Column aliases, resolved case-insensitively. `project` is what the Step 1
# and per-gene outputs actually call the cohort.
COHORT_COLS = ("project", "cohort", "dataset", "study")
MODULE_COLS = ("module", "signature", "program")
EFFECT_COLS = ("effect", "delta", "estimate", "g", "hedges_g", "score")
Z_COLS = ("z", "zscore", "z_score")
# The three axes of the 27-cell specification grid.
SPEC_PARTS = ("normalization", "n_bins", "detection_filter")

# Diverging map from the two histology hues the main figures use, so a
# heatmap and a forest plot mean the same thing by colour. Matplotlib's
# RdBu is avoided: it brings a third hue into the palette.
DIVERGING = LinearSegmentedColormap.from_list(
    "nrp_diverging", [BLUE, "#f7f7f7", VERM])

# Okabe-Ito, assigned in this order and never cycled. Past six series a
# panel is relabelled rather than given a seventh hue.
SERIES = [BLUE, VERM, GREEN, ORANGE, "#CC79A7", "#56B4E9"]

# Our own exports live under source_data/; never read them back in.
EXCLUDE = ("source_data",)

# Path tokens that mark a single-cell run. Bulk figures demote these so a
# shared filename (sensitivity.csv exists in both) cannot mislead them.
BULK_AVOID = ("luca", "s3_", "single_cell", "pseudobulk")


class Skip(Exception):
    """Inputs for this figure are absent or not in a usable shape."""


# --------------------------------------------------------------------------
# Column resolution
# --------------------------------------------------------------------------
def col(df: pd.DataFrame, *aliases: str) -> str:
    lower = {str(c).lower(): c for c in df.columns}
    for a in aliases:
        if a.lower() in lower:
            return lower[a.lower()]
    raise Skip("one of " + "/".join(aliases))


def opt_col(df: pd.DataFrame, *aliases: str):
    try:
        return col(df, *aliases)
    except Skip:
        return None


def any_col(df: pd.DataFrame, predicate) -> list:
    return [c for c in df.columns if predicate(str(c).lower())]


# --------------------------------------------------------------------------
# File scanning: declare columns, not filenames
# --------------------------------------------------------------------------
def candidates(results: Path, globs, avoid=()) -> list:
    """Files matching the globs, in glob order, with `avoid` paths last.

    `avoid` is a demotion, not an exclusion: a bulk figure should not silently
    pick up the single-cell run that happens to share a filename, but if the
    only matching file is that one, it is still better than skipping.
    """
    out, seen = [], set()
    for pat in globs:
        for p in sorted(results.glob(pat)):
            if not p.is_file() or p in seen:
                continue
            if any(x in p.as_posix() for x in EXCLUDE):
                continue
            seen.add(p)
            out.append(p)
    rank = {p: any(tok in p.as_posix().lower() for tok in avoid) for p in out}
    return sorted(out, key=lambda p: rank[p])


def scan(results: Path, globs, need, label: str, avoid=()) -> dict:
    """First CSV whose header satisfies `need`; headers only until one does.

    `need(header_frame)` returns the context dict for the builder and raises
    Skip naming the columns it wanted. Only the matching file is read in full,
    so pointing this at a directory of large matrices stays cheap.
    """
    files = candidates(results, globs, avoid)
    if not files:
        raise Skip("no file matched " + " | ".join(globs)
                   + "  (under " + str(results) + ")")
    tried = []
    for p in files:
        try:
            head = pd.read_csv(p, nrows=0)
        except Exception as exc:
            tried.append((p, "unreadable (" + type(exc).__name__ + ")"))
            continue
        try:
            ctx = need(head)
        except Skip as exc:
            tried.append((p, "no " + str(exc)))
            continue
        d = pd.read_csv(p)
        if d.empty:
            tried.append((p, "empty"))
            continue
        ctx["path"], ctx["d"] = p, d
        return ctx
    lines = []
    for p, why in tried[:5]:
        try:
            rel = p.relative_to(results)
        except ValueError:
            rel = p
        lines.append(str(rel) + " -- " + why)
    more = ("  (+" + str(len(tried) - 5) + " more)") if len(tried) > 5 else ""
    raise Skip("inspected " + str(len(files)) + " file(s), none carried "
               + label + ":\n          " + "\n          ".join(lines) + more)


def primary_only(d: pd.DataFrame) -> pd.DataFrame:
    """Drop the D-5 negative-control rows carried alongside primary results.

    sensitivity.csv gained a `role` column on 2026-11-17 when the replacement
    negative control was run through the specification grid, doubling the row
    count. Only role == "primary" belongs in a specification figure. Files
    without the column are returned untouched.
    """
    role = opt_col(d, "role")
    if role is None:
        return d
    keep = d[d[role].astype(str).str.lower() == "primary"]
    return keep if len(keep) else d


def order_by(values, preferred) -> list:
    seen = list(dict.fromkeys(str(v) for v in values))
    head = [v for v in preferred if v in seen]
    return head + [v for v in seen if v not in head]


def hist_of(cohort: str) -> str:
    c = str(cohort).upper()
    return "LUSC" if ("LUSC" in c or "LSCC" in c or "SCC" in c) else "LUAD"


def colour_of(cohort: str) -> str:
    return HIST[hist_of(cohort)]


def tidy(ax, title: str = "") -> None:
    if title:
        ax.set_title(title, color=INK, loc="left", pad=4)


def rotate(ax, labels, size: float = 5.8) -> None:
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=size)


# --------------------------------------------------------------------------
# S1 -- cohort composition and paired-sample distributions
# --------------------------------------------------------------------------
def s1_need(h):
    return {"cohort": col(h, *COHORT_COLS),
            "pairs": col(h, "n_pairs", "n_patients", "n", "pairs"),
            "hist": opt_col(h, "histology", "subtype")}


def s1_resolve(results: Path) -> dict:
    # Run of record first, so a cohort's n is the one the paper reports.
    return scan(results,
                [STEP1_DIR + "/per_cohort.csv", "stage0*/*.csv",
                 "**/*cohort*inventory*.csv", "**/per_cohort.csv", "**/*.csv"],
                s1_need, "a cohort column with a paired-sample count",
                avoid=BULK_AVOID)


def s1_draw(ctx, out: Path, sd: SourceData) -> None:
    d, c, n, h = ctx["d"], ctx["cohort"], ctx["pairs"], ctx["hist"]
    keep = [c, n] + ([h] if h else [])
    dd = d[keep].drop_duplicates(subset=[c]).dropna()
    dd = sd.record("S1a", dd, "csv", str(ctx["path"]),
                   "paired-sample count per cohort")
    cohorts = order_by(dd[c], COHORT_ORDER)
    vals = [float(dd[dd[c].astype(str) == ch][n].iloc[0]) for ch in cohorts]

    fig, ax = plt.subplots(figsize=(W1, 2.1))
    ax.bar(range(len(cohorts)), vals, width=0.62,
           color=[colour_of(ch) for ch in cohorts])
    for i, v in enumerate(vals):
        ax.text(i, v, "%d" % v, ha="center", va="bottom", fontsize=6,
                color=INK)
    rotate(ax, cohorts)
    ax.set_ylabel("Paired patients")
    save(fig, out, "figureS1_cohort_composition")


# --------------------------------------------------------------------------
# S2 -- pseudobulk asymmetry and its correction
# --------------------------------------------------------------------------
def s2_need(h):
    rhos = any_col(h, lambda c: c.startswith("rho_"))
    if not rhos:
        raise Skip("rho_* correlation columns")
    return {"group": col(h, "set", "stage", "state", "matching"),
            "cohort": opt_col(h, *COHORT_COLS),
            "rhos": rhos,
            "ps": {r: ("p_" + r[4:]) for r in rhos}}


def s2_resolve(results: Path) -> dict:
    return scan(results,
                ["depth_asymmetry*/*.csv", "**/*depth*.csv",
                 "**/*asymmetry*.csv", "**/*.csv"],
                s2_need, "a matched/unmatched column with rho_* columns")


def s2_draw(ctx, out: Path, sd: SourceData) -> None:
    d, g, rhos, ps = ctx["d"], ctx["group"], ctx["rhos"], ctx["ps"]
    c = ctx["cohort"]
    keep = [g] + rhos + [x for x in ps.values() if x in d.columns]
    if c:
        keep = [c] + keep
    dd = sd.record("S2a", d[keep].dropna(subset=rhos, how="all"), "csv",
                   str(ctx["path"]),
                   "module-score correlations with depth, detection and "
                   "cell-count ratio, before and after matching")

    # One panel per covariate, cohorts side by side, before against after.
    # Averaging the cohorts into one bar would hide exactly the variation
    # the correction is being judged on.
    a_vals = order_by(dd[g], ["unmatched", "before", "matched", "after"])
    b_vals = order_by(dd[c], COHORT_ORDER) if c else ["all"]
    # Fewer levels become the colour; more become the x positions. Colour is
    # only legible for a handful of series, and cycling it is never right.
    if c and len(b_vals) < len(a_vals):
        gcol, groups, xcol, cohorts = c, b_vals, g, a_vals
    else:
        gcol, groups, xcol, cohorts = g, a_vals, (c or g), b_vals
    x = np.arange(len(cohorts))
    width = 0.8 / max(len(groups), 1)

    fig, axes = plt.subplots(1, len(rhos), figsize=(W2, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for k, r in enumerate(rhos):
        ax = axes[k]
        for i, grp in enumerate(groups):
            vals, sig = [], []
            for ch in cohorts:
                sub = dd[dd[gcol].astype(str) == grp]
                if xcol in dd.columns:
                    sub = sub[sub[xcol].astype(str) == ch]
                vals.append(float(sub[r].mean()) if len(sub) else np.nan)
                pcol = ps.get(r)
                sig.append(bool(len(sub)) and pcol in sub.columns
                           and float(sub[pcol].min()) < 0.05)
            pos = x + (i - (len(groups) - 1) / 2) * width
            bars = ax.bar(pos, vals, width=width * 0.9,
                          color=SERIES[i % len(SERIES)],
                          label=str(grp) if k == 0 else None)
            for b, s_ in zip(bars, sig):
                if s_ and np.isfinite(b.get_height()):
                    off = 0.015 if b.get_height() >= 0 else -0.04
                    ax.text(b.get_x() + b.get_width() / 2,
                            b.get_height() + off, "*", ha="center",
                            fontsize=8, color=INK)
        rotate(ax, cohorts, 5.5)
        zero_line(ax, vertical=False)
        tidy(ax, r.replace("rho_delta_vs_", "").replace("rho_", ""))
        panel(ax, "abcdef"[k], dx=(-0.3 if k == 0 else -0.08))
    axes[0].set_ylabel("\u03c1 (module score vs covariate)")
    axes[0].legend(loc="best")
    axes[-1].text(1.0, 1.06, "* p < 0.05", transform=axes[-1].transAxes,
                  ha="right", fontsize=6, color=MUTED)
    save(fig, out, "figureS2_depth_asymmetry")


# --------------------------------------------------------------------------
# S3 -- ischaemia and RIN sensitivity, all modules
# --------------------------------------------------------------------------
def s3_need(h):
    rho = opt_col(h, "rho", "spearman", "correlation", "r")
    if rho is None:
        cands = any_col(h, lambda c: c.startswith("rho"))
        if not cands:
            raise Skip("a rho/correlation column")
        rho = cands[0]
    return {"module": col(h, *MODULE_COLS), "rho": rho,
            "p": opt_col(h, "p", "pval", "p_value", "p_spearman"),
            "covar": opt_col(h, "covariate", "variable", "confound", "term",
                             "axis")}


def s3_resolve(results: Path) -> dict:
    return scan(results,
                ["f1f2*/*.csv", "**/*ischaem*.csv", "**/*confound*.csv",
                 "**/*.csv"],
                s3_need, "a module column with a rho column")


def s3_draw(ctx, out: Path, sd: SourceData) -> None:
    d, m, rho, p, cv = (ctx["d"], ctx["module"], ctx["rho"],
                        ctx["p"], ctx["covar"])
    keep = [m, rho] + [c for c in (p, cv) if c]
    dd = sd.record("S3a", d[keep].dropna(subset=[rho]), "csv",
                   str(ctx["path"]), "module-confound correlations")

    mods = order_by(dd[m], MODULE_ORDER)
    groups = list(dict.fromkeys(dd[cv])) if cv else [None]
    fig, axes = plt.subplots(1, len(groups), figsize=(W2, 2.6),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for i, grp in enumerate(groups):
        sub = dd if grp is None else dd[dd[cv] == grp]
        sub = sub.drop_duplicates(subset=[m]).set_index(
            sub[m].astype(str)).reindex(mods)
        y = np.arange(len(mods))[::-1]
        fails = ((sub[p] < 0.05).fillna(False).to_numpy() if p
                 else np.zeros(len(mods), bool))
        axes[i].barh(y, sub[rho].to_numpy(),
                     color=[ORANGE if f else MUTED for f in fails], height=0.6)
        axes[i].set_xlabel("ρ")
        zero_line(axes[i])
        tidy(axes[i], "" if grp is None else str(grp))
        panel(axes[i], "abcdef"[i], dx=(-0.52 if i == 0 else -0.14), dy=1.14)
    axes[0].set_yticks(np.arange(len(mods))[::-1])
    axes[0].set_yticklabels(mods)
    if p:
        fig.suptitle("orange: p < 0.05", x=0.995, y=1.10, ha="right",
                     fontsize=6, color=ORANGE)
    save(fig, out, "figureS3_confound_sensitivity")


# --------------------------------------------------------------------------
# S4 -- expression-matched null construction
# --------------------------------------------------------------------------
def s4_need(h):
    return {"module": col(h, *MODULE_COLS),
            "bin": col(h, "bin", "decile", "expression_bin", "quantile"),
            "n": col(h, "n", "count", "n_genes", "genes")}


def s4_resolve(results: Path) -> dict:
    return scan(results,
                ["**/null_pool*.csv", "**/*bin_profile*.csv",
                 "**/*expression_bin*.csv", "**/*.csv"],
                s4_need, "module x expression-bin occupancy "
                         "(no run currently writes this)")


def s4_draw(ctx, out: Path, sd: SourceData) -> None:
    d, m, b, n = ctx["d"], ctx["module"], ctx["bin"], ctx["n"]
    dd = sd.record("S4a", d[[m, b, n]].dropna(), "csv", str(ctx["path"]),
                   "expression-bin occupancy per module")
    mods = order_by(dd[m], MODULE_ORDER)
    fig, axes = plt.subplots(1, len(mods), figsize=(W2, 2.2), sharey=True)
    axes = np.atleast_1d(axes)
    for i, mod in enumerate(mods):
        sub = dd[dd[m].astype(str) == mod].sort_values(b)
        axes[i].bar(sub[b], sub[n], width=0.8, color=BLUE)
        axes[i].set_xlabel("Expression bin")
        tidy(axes[i], str(mod))
        panel(axes[i], "abcdef"[i], dx=-0.18)
    axes[0].set_ylabel("Genes")
    save(fig, out, "figureS4_null_construction")


# --------------------------------------------------------------------------
# S5 -- negative-control performance across all analyses
# --------------------------------------------------------------------------
def s5_resolve(results: Path) -> dict:
    paths = [p for p in candidates(results, ["**/per_cohort.csv",
                                             "**/control*.csv"])]
    rows = []
    for p in paths:
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if d.empty:
            continue
        try:
            m, z = col(d, *MODULE_COLS), col(d, *Z_COLS)
        except Skip:
            continue
        c = opt_col(d, *COHORT_COLS)
        sub = d[[m, z] + ([c] if c else [])].copy()
        sub.columns = ["module", "z"] + (["analysis"] if c else [])
        if "analysis" not in sub:
            sub["analysis"] = p.parent.name
        sub["run"] = p.parent.name
        rows.append(sub)
    if not rows:
        raise Skip("no per_cohort.csv carried both a module and a z column")
    return {"d": pd.concat(rows, ignore_index=True), "paths": paths}


def s5_draw(ctx, out: Path, sd: SourceData) -> None:
    d = ctx["d"]
    d = d[d["module"].astype(str).str.lower().isin(
        {m.lower() for m in CONTROL_MODULES})]
    if d.empty:
        raise Skip("no rows for " + ", ".join(sorted(CONTROL_MODULES)))
    d = sd.record("S5a", d, "csv",
                  ", ".join(str(p) for p in ctx["paths"][:6]),
                  "control-module z in every run on disk")

    labels = list(dict.fromkeys(d["run"].astype(str) + " / "
                                + d["analysis"].astype(str)))
    ymap = {lab: i for i, lab in enumerate(labels[::-1])}
    fig, ax = plt.subplots(figsize=(W1, 0.17 * len(labels) + 1.1))
    ax.axvspan(-2.5, 2.5, color=FAINT, zorder=0)
    for _, r in d.iterrows():
        lab = str(r["run"]) + " / " + str(r["analysis"])
        pos = "proliferation" in str(r["module"]).lower()
        ax.scatter(r["z"], ymap[lab], s=11, zorder=3,
                   color=GREEN if pos else MUTED, edgecolors="none")
    ax.set_yticks(list(ymap.values()))
    ax.set_yticklabels(list(ymap.keys()), fontsize=5.5)
    ax.set_xlabel("Control z")
    zero_line(ax)
    ax.text(0.02, 0.02, "green: positive control   grey: negative   "
                        "band: |z| ≤ 2.5",
            transform=ax.transAxes, fontsize=5.5, color=MUTED)
    save(fig, out, "figureS5_negative_controls")


# --------------------------------------------------------------------------
# S6 -- leave-one-out estimates, all modules
# --------------------------------------------------------------------------
def s6_need(h):
    return {"module": col(h, *MODULE_COLS),
            "cohort": col(h, *COHORT_COLS),
            "effect": col(h, *EFFECT_COLS),
            "dropped": opt_col(h, "dropped", "left_out", "gene", "excluded")}


def s6_resolve(results: Path) -> dict:
    return scan(results, ["**/leave_one_out.csv", "**/*loo*.csv", "**/*.csv"],
                s6_need, "module, cohort and effect for leave-one-out",
                avoid=BULK_AVOID)


def s6_draw(ctx, out: Path, sd: SourceData) -> None:
    d, m, c, e = ctx["d"], ctx["module"], ctx["cohort"], ctx["effect"]
    keep = [m, c, e] + ([ctx["dropped"]] if ctx["dropped"] else [])
    dd = sd.record("S6a", d[keep].dropna(subset=[e]), "csv", str(ctx["path"]),
                   "leave-one-out estimates per module and cohort")
    mods = order_by(dd[m], MODULE_ORDER)
    ncol = min(3, len(mods))
    nrow = int(np.ceil(len(mods) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(W2, 1.9 * nrow + 0.4),
                             squeeze=False)
    fig.subplots_adjust(hspace=0.85, wspace=0.3)
    rng = np.random.default_rng(0)
    for k, mod in enumerate(mods):
        ax = axes[k // ncol][k % ncol]
        sub = dd[dd[m].astype(str) == mod]
        cohorts = order_by(sub[c], COHORT_ORDER)
        for i, ch in enumerate(cohorts):
            vals = sub[sub[c].astype(str) == ch][e].to_numpy()
            ax.scatter(np.full(len(vals), i) + rng.normal(0, 0.05, len(vals)),
                       vals, s=5, alpha=0.6, color=colour_of(ch),
                       edgecolors="none")
        rotate(ax, cohorts, 5.5)
        zero_line(ax, vertical=False)
        tidy(ax, str(mod))
        panel(ax, "abcdef"[k], dx=-0.2)
    for k in range(len(mods), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    save(fig, out, "figureS6_leave_one_out")


# --------------------------------------------------------------------------
# S7 -- per-gene effect distributions, all modules and cohorts
# --------------------------------------------------------------------------
def s7_need(h):
    return {"module": col(h, *MODULE_COLS),
            "cohort": col(h, *COHORT_COLS),
            "effect": col(h, *EFFECT_COLS),
            "gene": col(h, "gene", "symbol")}


def s7_resolve(results: Path) -> dict:
    return scan(results, ["per_gene/*.csv", "**/per_gene*.csv", "**/*.csv"],
                s7_need, "module, cohort, gene and effect", avoid=BULK_AVOID)


def s7_draw(ctx, out: Path, sd: SourceData) -> None:
    d, m, c, e = ctx["d"], ctx["module"], ctx["cohort"], ctx["effect"]
    dd = sd.record("S7a", d[[m, c, ctx["gene"], e]].dropna(subset=[e]), "csv",
                   str(ctx["path"]), "per-gene effects, every module/cohort")
    mods = order_by(dd[m], MODULE_ORDER)
    cohorts = order_by(dd[c], COHORT_ORDER)
    rng = np.random.default_rng(0)

    rows = [(mod, ch) for mod in mods for ch in cohorts
            if len(dd[(dd[m].astype(str) == mod)
                      & (dd[c].astype(str) == ch)])]
    fig, ax = plt.subplots(figsize=(W2 * 0.8, 0.26 * len(rows) + 0.9))
    labels = []
    for y, (mod, ch) in enumerate(rows):
        vals = dd[(dd[m].astype(str) == mod)
                  & (dd[c].astype(str) == ch)][e].to_numpy()
        ax.scatter(vals, np.full(len(vals), y) + rng.normal(0, 0.09, len(vals)),
                   s=4, alpha=0.6, color=colour_of(ch), edgecolors="none")
        ax.scatter([np.median(vals)], [y], marker="|", s=80, lw=1.1,
                   color=INK, zorder=4)
        labels.append(str(mod) + "  " + str(ch))
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=5.5)
    ax.set_xlabel("Per-gene effect")
    ax.text(0.99, 1.01, "vertical rule: median", transform=ax.transAxes,
            ha="right", fontsize=6, color=MUTED)
    zero_line(ax)
    save(fig, out, "figureS7_per_gene_distributions")


# --------------------------------------------------------------------------
# S8 -- specification grid in full
# --------------------------------------------------------------------------
def s8_need(h):
    parts = [c for c in h.columns if str(c).lower() in SPEC_PARTS]
    spec = opt_col(h, "spec", "specification", "config", "spec_id")
    if not parts and spec is None:
        raise Skip("the specification axes "
                   + "/".join(SPEC_PARTS) + " or a spec column")
    return {"z": col(h, *Z_COLS), "cohort": col(h, *COHORT_COLS),
            "module": opt_col(h, *MODULE_COLS),
            "parts": parts, "spec": spec}


def s8_resolve(results: Path) -> dict:
    # The bulk specification grid, not the single-cell one that shares its
    # filename: the run of record first, LuCA paths last.
    return scan(results,
                [STEP1_DIR + "/sensitivity.csv", "sensitivity*/*.csv",
                 "**/sensitivity.csv", "**/*spec*grid*.csv",
                 "**/*sensitivity*.csv", "**/*.csv"],
                s8_need, "z with the specification axes", avoid=BULK_AVOID)


def s8_draw(ctx, out: Path, sd: SourceData) -> None:
    d = primary_only(ctx["d"])
    z, c, m = ctx["z"], ctx["cohort"], ctx["module"]
    parts, spec = ctx["parts"], ctx["spec"]

    keep = [c, z] + parts + [x for x in (m, spec) if x]
    dd = d[keep].dropna(subset=[z]).copy()
    if parts:
        dd["_spec"] = dd[parts].astype(str).agg(" | ".join, axis=1)
    else:
        dd["_spec"] = dd[spec].astype(str)
    dd["_row"] = (dd[c].astype(str) if m is None
                  else dd[m].astype(str) + "  " + dd[c].astype(str))
    dd = sd.record("S8a", dd, "csv", str(ctx["path"]),
                   "competitive z for every specification"
                   + (", role == primary only" if opt_col(d, "role") else ""))

    if m is None:
        row_order = order_by(dd["_row"], COHORT_ORDER)
    else:
        row_order = [mm + "  " + ch for mm in order_by(dd[m], MODULE_ORDER)
                     for ch in order_by(dd[c], COHORT_ORDER)]
    grid = dd.pivot_table(index="_row", columns="_spec", values=z,
                          aggfunc="mean")
    grid = grid.reindex([r for r in row_order if r in grid.index])
    lim = float(np.nanmax(np.abs(grid.to_numpy()))) or 1.0

    fig, ax = plt.subplots(figsize=(W2, 0.30 * len(grid) + 2.2))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=DIVERGING,
                   vmin=-lim, vmax=lim)
    ax.set_yticks(range(len(grid)))
    ax.set_yticklabels(grid.index, fontsize=6)
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels(grid.columns, fontsize=5, rotation=90)
    ax.set_xlabel(" | ".join(parts) if parts else "Specification")
    # |z| = 1.96 is the line the text refers to; mark the cells that cross it.
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid.to_numpy()[i, j]
            if np.isfinite(v) and abs(v) >= 1.96:
                ax.text(j, i, "*", ha="center", va="center",
                        fontsize=8, color=INK)
    ax.set_title("* |z| ≥ 1.96", loc="right", fontsize=6,
                 color=MUTED, pad=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Competitive z", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "figureS8_specification_grid")


# --------------------------------------------------------------------------
# S9 -- single-cell per-cell-type results
# --------------------------------------------------------------------------
def s9_need(h):
    return {"cell": col(h, "cell_type", "celltype", "cell", "annotation",
                        "compartment", "matrix", "cell_type_coarse",
                        "ann_level_2", "ann_level_3", "label", "population",
                        "lineage"),
            "module": col(h, *MODULE_COLS),
            "z": col(h, *Z_COLS),
            "q": opt_col(h, "q", "q_value", "qval", "fdr", "padj"),
            "p": opt_col(h, "p", "pval", "p_value")}


def s9_resolve(results: Path) -> dict:
    return scan(results, ["s3*/*.csv", "**/*cell_type*.csv",
                          "**/*celltype*.csv", "**/luca*/*.csv", "**/*.csv"],
                s9_need, "cell type, module and z")


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q within the family handed in. Nothing else here
    computes a statistic; this one is unavoidable because the per-cell-type
    file stores p and the manuscript reports the family-corrected value."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    v = p[ok]
    n = v.size
    if n:
        order = np.argsort(v)
        ranked = v[order] * n / np.arange(1, n + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(n)
        out[order] = np.clip(ranked, 0, 1)
        q[ok] = out
    return q


def s9_draw(ctx, out: Path, sd: SourceData) -> None:
    d, ct, m, z, q = ctx["d"], ctx["cell"], ctx["module"], ctx["z"], ctx["q"]
    p = ctx.get("p")
    cols = [ct, m, z] + [c for c in (q, p) if c]
    dd = d[cols].dropna(subset=[z]).copy()
    note = "per-cell-type module z"
    if q is None and p is not None:
        # The BH family is the hypothesis-relevant tests only: the paper
        # applies BH across 45 of the 54, excluding the control modules,
        # which are diagnostics rather than hypotheses. Correcting across
        # all 54 would inflate the family and shrink every q.
        hyp = ~dd[m].astype(str).str.lower().str.contains("control")
        dd["q_bh"] = np.nan
        dd.loc[hyp, "q_bh"] = bh(dd.loc[hyp, p].to_numpy())
        q = "q_bh"
        note += ("; q by BH across the " + str(int(hyp.sum()))
                 + " hypothesis-relevant tests of " + str(len(dd))
                 + " (control modules excluded from the family)")
    elif q:
        note += " with BH q as stored"
    dd = sd.record("S9a", dd, "csv", str(ctx["path"]), note)
    grid = dd.pivot_table(index=ct, columns=m, values=z, aggfunc="mean")
    grid = grid[order_by(grid.columns, MODULE_ORDER)]
    lim = float(np.nanmax(np.abs(grid.to_numpy()))) or 1.0

    fig, ax = plt.subplots(figsize=(W1 * 1.5, 0.28 * len(grid) + 1.4))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=DIVERGING,
                   vmin=-lim, vmax=lim)
    ax.set_xticks(range(len(grid.columns)))
    ax.set_xticklabels(grid.columns, rotation=30, ha="right", fontsize=6)
    ax.set_yticks(range(len(grid)))
    ax.set_yticklabels(grid.index, fontsize=6)
    if q:
        qg = dd.pivot_table(index=ct, columns=m, values=q, aggfunc="min")
        qg = qg.reindex(index=grid.index, columns=grid.columns)
        for i in range(qg.shape[0]):
            for j in range(qg.shape[1]):
                v = qg.to_numpy()[i, j]
                if np.isfinite(v) and v < 0.05:
                    ax.text(j, i, "*", ha="center", va="center", fontsize=8,
                            color=INK)
        # Above the heatmap: the rotated module labels sit below it and
        # bbox="tight" crops to whatever they reach.
        ax.set_title("* BH q < 0.05"
                     + (" (hypothesis modules only)" if q == "q_bh" else ""),
                     loc="right", fontsize=6, color=MUTED, pad=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Competitive z", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    save(fig, out, "figureS9_per_cell_type")


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------
SPECS = [
    (1, "Cohort composition and paired-sample distributions",
     s1_resolve, s1_draw),
    (2, "Pseudobulk asymmetry and its correction", s2_resolve, s2_draw),
    (3, "Ischaemia and RIN sensitivity, all modules", s3_resolve, s3_draw),
    (4, "Expression-matched null construction", s4_resolve, s4_draw),
    (5, "Negative-control performance across all analyses",
     s5_resolve, s5_draw),
    (6, "Leave-one-out estimates, all modules", s6_resolve, s6_draw),
    (7, "Per-gene effect distributions, all modules and cohorts",
     s7_resolve, s7_draw),
    (8, "Specification grid in full", s8_resolve, s8_draw),
    (9, "Single-cell per-cell-type results", s9_resolve, s9_draw),
]


def inspect(results: Path) -> None:
    files = candidates(results, ["**/*.csv"])
    print("CSV files under " + str(results) + " (" + str(len(files)) + ")\n")
    for p in files:
        try:
            head = pd.read_csv(p, nrows=0)
            n = sum(1 for _ in open(p, "rb")) - 1
            cols = ", ".join(map(str, head.columns))
        except Exception as exc:
            print("  " + str(p.relative_to(results))
                  + "\n      unreadable: " + str(exc))
            continue
        print("  " + str(p.relative_to(results)) + "   [" + str(n) + " rows]")
        print("      " + cols)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures/supp"))
    ap.add_argument("--figures", default="1,2,3,4,5,6,7,8,9")
    ap.add_argument("--list", action="store_true",
                    help="report what is buildable and exit")
    ap.add_argument("--inspect", action="store_true",
                    help="print every CSV with its columns and exit")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any requested figure was skipped")
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--no-source-data", action="store_true")
    a = ap.parse_args()

    if a.inspect:
        inspect(a.results)
        return

    wanted = {int(x) for x in a.figures.split(",") if x.strip()}
    set_style()
    np.random.seed(a.seed)

    plan = []
    for num, title, resolve, draw in SPECS:
        if num not in wanted:
            continue
        try:
            plan.append((num, title, resolve(a.results), draw, None))
        except Skip as exc:
            plan.append((num, title, None, draw, str(exc)))

    print("Supplementary figures, readiness against " + str(a.results))
    for num, title, ctx, _, why in plan:
        print("  S%-2d %s  %s" % (num, "BUILD" if ctx else "SKIP ", title))
        if ctx:
            print("        from " + str(ctx["path"])
                  if "path" in ctx else "        from several files")
        if why:
            print("        " + why)
    if a.list:
        return

    sd = SourceData(a.out, enabled=not a.no_source_data)
    for _, _, ctx, _, _ in plan:
        if not ctx:
            continue
        for key in ("path", "paths"):
            v = ctx.get(key)
            for p in ([v] if isinstance(v, Path) else (v or [])):
                sd.note_input(p)

    print("\nFigures -> " + str(a.out))
    built, skipped = [], [n for n, _, c, _, _ in plan if c is None]
    for num, title, ctx, draw, _ in plan:
        if ctx is None:
            continue
        try:
            draw(ctx, a.out, sd)
            built.append(num)
        except Skip as exc:
            print("  S%d skipped: %s" % (num, exc))
            skipped.append(num)
        except Exception as exc:
            print("  S%d FAILED: %s: %s" % (num, type(exc).__name__, exc))
            skipped.append(num)

    sd.finish(Path(__file__).resolve(), a.seed)
    print(("\nBuilt " + ", ".join("S%d" % n for n in built)) if built
          else "\nNothing built")
    if skipped:
        print("Skipped " + ", ".join("S%d" % n for n in sorted(set(skipped))))
    if a.strict and skipped:
        sys.exit(1)


if __name__ == "__main__":
    main()
