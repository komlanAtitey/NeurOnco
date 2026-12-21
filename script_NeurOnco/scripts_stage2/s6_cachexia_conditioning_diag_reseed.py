#!/usr/bin/env python3
"""S6: is the myeloid cachexia signal separable from generic inflammatory activation?

    python s6_cachexia_conditioning.py \
        --h5ad data_original_luca/46e0287b-….h5ad \
        --celltype-col cell_type_major \
        --celltype cDC2 --celltype Macrophage --celltype Monocyte \
        --celltype "Macrophage alveolar" --celltype "Mast cell" \
        --require tissue=lung --require "disease=lung adenocarcinoma" \
        --gmt data/msigdb/h.all.v2024.1.Hs.symbols.gmt \
        --out results/s6_conditioning

THE QUESTION
`humoral_cachexia` is flat in every bulk cohort and in LuCA whole tissue
(|z| <= 1.1 across seven analyses) yet elevated within myeloid and stromal
compartments (S3: cDC z = +5.91 q = 0.023, macrophage +3.83, stromal +3.62,
mast +2.34). It is the only positive signal anywhere in this project.

It is also the least defensible one. IL6, IL1B, TNF, CSF3 and SPP1 are generic
markers of tumour-associated myeloid activation, expected in essentially any
solid tumour. Until cachexia signalling is separated from inflammatory
activation, the elevation cannot be read as support for the cachexia arm of the
hypothesis.

THE CIRCULARITY THIS SCRIPT EXISTS TO AVOID
IL6, IL1B, TNF and CSF3 are themselves members of
HALLMARK_INFLAMMATORY_RESPONSE and HALLMARK_TNFA_SIGNALING_VIA_NFKB.
Conditioning the cachexia score on an inflammation score that CONTAINS the
cachexia genes would put the outcome inside the covariate, and the coefficient
would attenuate for arithmetic reasons that have nothing to do with biology.

So the inflammation score is built with CROSS-MODULE EXCLUSION: every gene that
belongs to the cachexia module, to the restricted module, or to the named
single genes is removed from the inflammation set before the score is formed.
The count removed is reported. This mirrors the cross-module exclusion the
project's own competitive null already applies.

A SECOND OVERLAP, REPORTED NOT REMOVED
The inflammation sets also overlap R-4's dissociation-stress set: JUN, FOS,
SOCS3, ZFP36, DUSP1, KLF6, NR4A1, PPP1R15A, ATF3 and IER2 are NF-kB / TNF
response genes as well as immediate-early stress genes. Conditioning on
inflammation therefore partly conditions on dissociation stress. That overlap
is reported rather than removed, because removing it would strip the
inflammation set of its NF-kB core and leave a covariate that no longer
measures inflammation. R-4 found `humoral_cachexia` does NOT track dissociation
stress in either cohort (rho = +0.262, +0.233), so this is a reporting
obligation rather than a live confound.

WHAT IT COMPUTES, per cell type
Cell-level within-donor regressions, estimator and inference imported unchanged
from r3_framework_comparison.py (verified against explicit OLS to 1e-14, and
null-calibrated: cell-scaled inference rejects a true null 81% of the time, the
donor bootstrap 6-8%, the donor-level paired test 4-6%).

    M0:  score ~ T + log(L) + G                      + donor
    M1:  score ~ T + log(L) + G + inflammation_score + donor

for four outcomes: the full cachexia module, the restricted module with the
five generic activation genes removed, GDF15, and IL6. Plus the donor-level
paired anchor for each.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import hashlib as _hashlib


def _load_by_path(name: str, *cands: Path):
    for c in cands:
        if c.exists():
            spec = importlib.util.spec_from_file_location(name, c)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


HERE = Path(__file__).resolve().parent
r3 = _load_by_path("_r3", HERE / "r3_framework_comparison.py",
                   HERE.parent / "r3_framework_comparison.py",
                   Path("r3_framework_comparison.py"))
if r3 is None:
    sys.exit("could not find r3_framework_comparison.py — it holds the "
             "verified estimator and bootstrap, which are reused here rather "
             "than reimplemented. Put it beside this script.")
s1 = _load_by_path("_s1", HERE / "stage1_histology.py",
                   HERE.parent / "stage1_histology.py",
                   Path("stage1_histology.py"))
if s1 is None:
    sys.exit("could not find stage1_histology.py — the cachexia module's "
             "membership is taken from the project's own definition, never "
             "hardcoded here.")

# ---------------------------------------------------------------------------
# FROZEN DECLARATIONS — fixed before the script was run on any real matrix.
# ---------------------------------------------------------------------------

# The five genes named in s3-result-cellular-source.md as generic markers of
# tumour-associated myeloid activation. The restricted module is the project's
# `humoral_cachexia` MINUS these.
GENERIC_ACTIVATION = ["IL6", "IL1B", "TNF", "CSF3", "SPP1"]

# Named single genes, the two with the most specific cachexia literature.
NAMED_GENES = ["GDF15", "IL6"]

# Preferred inflammation reference: MSigDB hallmark sets, loaded from GMT.
HALLMARK_SETS = ["HALLMARK_INFLAMMATORY_RESPONSE",
                 "HALLMARK_TNFA_SIGNALING_VIA_NFKB"]

# Fallback ONLY if no GMT is supplied. A declared, deliberately conservative
# NF-kB / TNF-response core. It is an APPROXIMATION and is labelled as such in
# every output, following the precedent set in secondary-analyses-plan.md S1
# ("built-in curated approximations otherwise, labelled as such"). It is not a
# substitute for the hallmark sets and a result resting on it is reported as
# resting on it.
INFLAMMATION_FALLBACK = [
    "NFKB1", "NFKB2", "RELA", "RELB", "NFKBIA", "NFKBIE", "TNFAIP3",
    "CXCL1", "CXCL2", "CXCL3", "CXCL8", "CCL2", "CCL3", "CCL4", "CCL20",
    "ICAM1", "VCAM1", "SELE", "PTGS2", "SOD2", "BIRC3", "TRAF1",
    "SOCS3", "ZFP36", "DUSP1", "KLF6", "NR4A1", "PPP1R15A", "ATF3", "IER2",
    "JUN", "JUNB", "FOS", "FOSB", "EGR1", "IER3", "GADD45B", "BCL3",
    "SGK1", "PLAUR", "SERPINE1", "LIF", "CSF2", "IL1A", "IL18", "CD83",
]

# R-4's dissociation-stress set, for the overlap report.
STRESS_SET = [
    "FOS", "FOSB", "JUN", "JUNB", "JUND", "EGR1", "ATF3",
    "HSPA1A", "HSPA1B", "HSPB1", "DNAJB1", "DNAJA1",
    "DUSP1", "IER2", "SOCS3", "ZFP36", "NR4A1", "KLF6", "PPP1R15A",
]

CELL_DETECT_FLOOR = 0.05   # below this fraction of nonzero cells an outcome is
                           # a DETECTION-FREQUENCY contrast, not an expression
                           # contrast. R-3 found ADRB1 at 0.89% and the lesson
                           # is explicit: a sample-level detection bar says
                           # nothing about cell-level detection, because a
                           # pseudobulk group sums thousands of cells.
MIN_SET_GENES = 3          # below this a score is too thin to interpret
MIN_DONORS = 10            # per single-cell-expansion-plan.md

# WITHDRAWN BEFORE FIRST USE, 2026-11-18. An earlier draft of this file gated
# the verdict on M1 retaining >= 50% of M0's coefficient. That criterion is
# conceptually wrong and a synthetic test caught it: in a fixture with a
# genuine direct effect of 0.5 PLUS a large mediated path, M1 recovered
# beta = +0.486 at the bootstrap floor while retaining only 40% of M0 -- and
# the rule closed a signal that was real by construction.
#
# The reason is that M0 is the TOTAL effect, inflating the denominator by
# whatever runs through inflammation. A fully genuine direct effect can retain
# an arbitrarily small fraction of the total when the mediated path is large.
# Retention measures how much is mediated, NOT whether anything survives.
#
# The verdict therefore turns ONLY on whether M1 excludes zero with the same
# sign, and `retained_fraction` is reported as a descriptive quantity.
#
# MEDIATOR OR CONFOUNDER -- a limit stated in advance.
# If inflammation is a MEDIATOR (tumour -> myeloid activation -> cachexia
# cytokine expression), then M1 is a direct-effect estimate, attenuation is
# expected rather than damning, and conditioning blocks a real causal path.
# If it is a CONFOUNDER, M1 is the corrected estimate. These cross-sectional
# data cannot distinguish the two, and conditioning on a mediator can open a
# backdoor through unmeasured common causes (collider stratification). So S6
# establishes whether the cachexia score carries information BEYOND the
# inflammation score. It does not establish causal direction, and a surviving
# coefficient is not by itself evidence of a cachexia-specific mechanism.
B_BOOT = 2000


def read_gmt(path: Path, wanted) -> dict:
    out = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if parts and parts[0] in wanted:
                out[parts[0]] = [g for g in parts[2:] if g]
    return out


def score(vals, idx, lib):
    """Mean log1p-CP10K over the set's members. Declared, not inferred."""
    if len(idx) == 0:
        return None
    sub = vals[:, idx]
    return np.log1p(sub / np.maximum(lib, 1.0)[:, None] * r3.CELL_SCALE
                    ).mean(axis=1)


def fit(y, Z, donor_codes, n_donors, rng):
    b, ci, p, nd = r3.arm_b(y, Z, donor_codes, n_donors, rng, B_BOOT)
    return {"beta": b, "ci_lo": ci[0], "ci_hi": ci[1], "p": p, "draws": nd}


def donor_level(y, donor_codes, cond, n_donors):
    dt = np.array([y[(donor_codes == i) & (cond == 1)].mean()
                   for i in range(n_donors)])
    dn = np.array([y[(donor_codes == i) & (cond == 0)].mean()
                   for i in range(n_donors)])
    d = dt - dn
    wp = (float(stats.wilcoxon(dt, dn).pvalue)
          if not np.allclose(d, 0) else np.nan)
    return float(d.mean()), wp


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", type=Path, required=True)
    ap.add_argument("--celltype-col", required=True)
    ap.add_argument("--celltype", action="append", required=True)
    ap.add_argument("--patient-col", default="donor_id")
    ap.add_argument("--origin-col", default="origin")
    ap.add_argument("--require", action="append", default=[])
    ap.add_argument("--gmt", type=Path, default=None,
                    help="MSigDB symbols GMT. Without it the declared "
                         "fallback approximation is used and every output "
                         "says so.")
    ap.add_argument("--out", type=Path, default=Path("results/s6_conditioning"))
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--diagnostic-gene", action="append", default=[],
                       help="extra single-gene outcome, reported OUTSIDE the "
                            "confirmatory BH family. Diagnostic only: these "
                            "rows carry confirmatory=False and a diag: prefix, "
                            "and must never be added to the declared family.")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    print("=" * 78)
    print("S6  CACHEXIA SIGNAL versus GENERIC INFLAMMATORY ACTIVATION")
    print("=" * 78)

    # ---- gene sets --------------------------------------------------------
    import h5py
    with h5py.File(a.h5ad, "r") as f:
        _, is_raw = r3.matrix_path(f)
        genes = r3.var_names(f, is_raw)
    gpos = {}
    for i, g in enumerate(genes):
        gpos.setdefault(g, i)
    cmods, _, _ = s1.cohort_modules(gpos)
    if "humoral_cachexia" not in cmods:
        sys.exit("humoral_cachexia not in the project's module set")
    cachexia = list(cmods["humoral_cachexia"])
    restricted = [g for g in cachexia if g not in GENERIC_ACTIVATION]
    print(f"  cachexia module (project definition): {len(cachexia)} genes")
    print(f"  restricted module (minus "
          f"{', '.join(GENERIC_ACTIVATION)}): {len(restricted)} genes")

    if a.gmt and a.gmt.exists():
        gmt = read_gmt(a.gmt, set(HALLMARK_SETS))
        missing = [s for s in HALLMARK_SETS if s not in gmt]
        if missing:
            sys.exit(f"GMT lacks {missing}")
        infl_raw = sorted({g for s in HALLMARK_SETS for g in gmt[s]})
        infl_src = "MSigDB hallmark (" + " + ".join(HALLMARK_SETS) + ")"
    else:
        infl_raw = sorted(set(INFLAMMATION_FALLBACK))
        infl_src = ("DECLARED FALLBACK APPROXIMATION — no GMT supplied; "
                    "not the hallmark sets")
        print("\n  WARNING: no --gmt supplied. Using the declared fallback "
              "inflammation set.\n  Every result below rests on an "
              "approximation and must be reported as such.")

    # ---- cross-module exclusion: the covariate must not contain the outcome
    excl = set(cachexia) | set(restricted) | set(NAMED_GENES)
    infl = [g for g in infl_raw if g not in excl]
    removed = sorted(set(infl_raw) & excl)
    print(f"\n  inflammation set: {infl_src}")
    print(f"    {len(infl_raw)} declared -> {len(infl)} after cross-module "
          f"exclusion")
    if removed:
        print(f"    REMOVED as outcome members: {', '.join(removed)}")
        print("    (an inflammation covariate containing the cachexia genes "
              "would attenuate\n     the coefficient for arithmetic reasons, "
              "not biological ones)")
    ov = sorted(set(infl) & set(STRESS_SET))
    if ov:
        print(f"    overlaps R-4's dissociation-stress set in {len(ov)} genes: "
              f"{', '.join(ov)}")
        print("    Reported, not removed: stripping the NF-kB core would "
              "leave a covariate that\n     no longer measures inflammation. "
              "R-4 found humoral_cachexia does NOT track\n     dissociation "
              "stress (rho = +0.262, +0.233), so this is a reporting "
              "obligation.")

    outcomes = {"cachexia_full": cachexia, "cachexia_restricted": restricted}
    union = sorted(set(cachexia) | set(restricted) | set(infl)
                   | set(NAMED_GENES))
    present = [g for g in union if g in gpos]
    absent = [g for g in union if g not in gpos]
    if absent:
        print(f"\n  {len(absent)} of {len(union)} genes absent from the "
              f"matrix (atlas carries 17,764)")
    gene_idx = np.array([gpos[g] for g in present])
    col = {g: i for i, g in enumerate(present)}

    # ---- cells ------------------------------------------------------------
    print(f"\n  reading obs from {a.h5ad.name}")
    obs = r3.read_obs(a.h5ad)
    keep_mask = pd.Series(True, index=obs.index)
    for s in a.require:
        c_, v = s.split("=", 1)
        allowed = {x.strip().lower() for x in v.split(",")}
        keep_mask &= obs[c_].astype(str).str.lower().isin(allowed)
    o = obs[a.origin_col].astype(str).str.lower()
    cond_s = pd.Series(pd.NA, index=obs.index, dtype="object")
    cond_s[o.str.contains(r"normal|adjacent|healthy|non.?malignant|control",
                          regex=True, na=False)] = "normal"
    cond_s[o.str.contains(r"tumor|tumour|malignant|primary|carcinom|cancer",
                          regex=True, na=False)] = "tumor"
    both = (o.str.contains(r"tumor|tumour|malignant|primary|carcinom|cancer",
                           na=False)
            & o.str.contains(r"normal|adjacent|healthy|non.?malignant|control",
                             na=False))
    cond_s[both] = "normal"
    cond_s[o.str.contains("metasta", regex=True, na=False)] = pd.NA
    cond_s[~keep_mask] = pd.NA
    ct_all = obs[a.celltype_col].astype(str)
    cond_s[~ct_all.isin(a.celltype)] = pd.NA

    key = (obs[a.patient_col].astype(str) + "|" + ct_all + "|"
           + cond_s.astype(str)).where(cond_s.notna())
    sizes = key.value_counts()
    ok = set(sizes[sizes >= r3.MIN_CELLS].index)
    cond_s[~key.isin(ok)] = pd.NA
    keep = cond_s.notna().to_numpy()
    print(f"  {int(keep.sum()):,} cells clearing --min-cells "
          f"{r3.MIN_CELLS} per (donor, cell type, condition)")

    print("  streaming per-cell values")
    vals, lib, det, _ = r3.stream_cells(a.h5ad, keep, gene_idx)
    ct = ct_all[keep].to_numpy()
    dser = obs[a.patient_col].astype(str)[keep]
    cond = (cond_s[keep].astype(str) == "tumor").to_numpy().astype(np.int8)

    infl_idx = np.array([col[g] for g in infl if g in col])
    if len(infl_idx) < MIN_SET_GENES:
        sys.exit(f"inflammation score has only {len(infl_idx)} genes present")

    rows = []
    for cell_type in a.celltype:
        m = ct == cell_type
        if not m.any():
            print(f"\n[{cell_type}] no cells; skipped")
            continue
        dsub = dser.to_numpy()[m]
        donors = sorted(set(dsub))
        dmap = {d: i for i, d in enumerate(donors)}
        dc = np.array([dmap[d] for d in dsub], dtype=np.int32)
        cs = cond[m]
        paired = np.array([((dc == i) & (cs == 1)).any()
                           and ((dc == i) & (cs == 0)).any()
                           for i in range(len(donors))])
        kd = paired[dc]
        if int(paired.sum()) < MIN_DONORS:
            print(f"\n[{cell_type}] {int(paired.sum())} paired donors — "
                  f"below {MIN_DONORS}; NOT EVALUABLE")
            continue
        remap = {o_: n_ for n_, o_ in enumerate(np.flatnonzero(paired))}
        dc2 = np.array([remap[int(x)] for x in dc[kd]], dtype=np.int32)
        nd = int(paired.sum())
        vs, ls, gs, cs2 = vals[m][kd], lib[m][kd], det[m][kd], cs[kd]

        print(f"\n{'-' * 78}\n[{cell_type}]  {len(cs2):,} cells, "
              f"{nd} paired donors\n{'-' * 78}")

        infl_score = score(vs, infl_idx, ls)
        Z0 = np.column_stack([cs2.astype(float), np.log(np.maximum(ls, 1.0)),
                              gs.astype(float)])
        Z1 = np.column_stack([Z0, infl_score])

        targets = dict(outcomes)
        for g in NAMED_GENES:
            if g in col:
                targets[f"gene:{g}"] = [g]
        # Diagnostic single-gene outcomes. Reported OUTSIDE the confirmatory
        # BH family: the `diag:` prefix excludes them by construction, and the
        # `confirmatory` CSV column records it. These describe the per-gene
        # structure of a module score; they cannot change a module verdict.
        for g in a.diagnostic_gene:
            if g not in col:
                print(f"  diag:{g:<17s} not in streamed gene set -> SKIPPED")
                continue
            if f"gene:{g}" in targets:
                print(f"  diag:{g:<17s} already a confirmatory outcome -> SKIPPED")
                continue
            targets[f"diag:{g}"] = [g]

        for name, members in targets.items():
            idx = np.array([col[g] for g in members if g in col])
            if len(idx) == 0:
                print(f"  {name:22s} no members present -> NOT EVALUABLE")
                continue
            if len(members) > 1 and len(idx) < MIN_SET_GENES:
                print(f"  {name:22s} only {len(idx)} of {len(members)} "
                      "members present -> NOT EVALUABLE")
                continue
            y = score(vs, idx, ls)
            frac = float((vs[:, idx] > 0).any(axis=1).mean())
            flag = frac < CELL_DETECT_FLOOR

            # Per-outcome bootstrap seeding. The shared sequential `rng`
            # made an outcome's CI depend on how many outcomes preceded it,
            # which is not a property of the data: adding diagnostic outcomes
            # moved confirmatory CIs in a later cell type while leaving every
            # beta and donor anchor identical. A stable hash of
            # (cell_type, outcome) makes each outcome's draws independent of
            # the outcome list and of processing order.
            _oseed = int.from_bytes(
                _hashlib.sha256(f"{cell_type}|{name}".encode()).digest()[:8],
                "big")
            m0 = fit(y, Z0, dc2, nd, np.random.default_rng([_oseed, 0]))
            m1 = fit(y, Z1, dc2, nd, np.random.default_rng([_oseed, 1]))
            dl, dlp = donor_level(y, dc2, cs2, nd)
            atten = (abs(m1["beta"]) / abs(m0["beta"])
                     if m0["beta"] != 0 else np.nan)

            print(f"  {name:22s} detection {frac:6.2%}"
                  + ("  [DETECTION-FREQUENCY CONTRAST]" if flag else ""))
            print(f"    M0 unconditioned   beta = {m0['beta']:+.5f}  "
                  f"CI [{m0['ci_lo']:+.5f}, {m0['ci_hi']:+.5f}]  "
                  f"p = {m0['p']:.4g}")
            print(f"    M1 + inflammation  beta = {m1['beta']:+.5f}  "
                  f"CI [{m1['ci_lo']:+.5f}, {m1['ci_hi']:+.5f}]  "
                  f"p = {m1['p']:.4g}   retains {atten:.0%}")
            print(f"    donor-level anchor delta = {dl:+.5f}  "
                  f"Wilcoxon p = {dlp:.4g}")

            rows.append({
                "cell_type": cell_type, "outcome": name,
                "confirmatory": not name.startswith("diag:"),
                "n_cells": int(len(cs2)), "n_donors": nd,
                "detection_frac": frac,
                "detection_frequency_contrast": bool(flag),
                "m0_beta": m0["beta"], "m0_ci_lo": m0["ci_lo"],
                "m0_ci_hi": m0["ci_hi"], "m0_p": m0["p"],
                "m1_beta": m1["beta"], "m1_ci_lo": m1["ci_lo"],
                "m1_ci_hi": m1["ci_hi"], "m1_p": m1["p"],
                "retained_fraction": atten,
                "donor_delta": dl, "donor_wilcoxon_p": dlp,
                "inflammation_source": infl_src,
                "inflammation_n_genes": int(len(infl_idx)),
                "inflammation_removed_as_outcome": ";".join(removed),
                "inflammation_stress_overlap": ";".join(ov),
            })

    out = pd.DataFrame(rows)
    out.to_csv(a.out / "conditioning.csv", index=False)

    print(f"\n{'=' * 78}\nREADING (fixed before the numbers were seen)\n"
          f"{'=' * 78}")
    print("  BH is NOT applied here. The family spans cell types x {full, "
          "restricted} plus the\n  two named genes, and its size must be "
          "declared before correction — the 54-vs-45\n  declaration moved the "
          "S3 survivor count from five to two. Correct across\n  "
          "conditioning.csv, excluding controls and the `other` category.\n")
    if not len(out):
        print("  nothing evaluable.")
    else:
        for cell_type, sub in out.groupby("cell_type"):
            full = sub[sub.outcome == "cachexia_full"]
            rest = sub[sub.outcome == "cachexia_restricted"]
            if not len(full) or not len(rest):
                continue
            f0, f1 = full.iloc[0], rest.iloc[0]
            m1_sig = np.isfinite(f0.m1_p) and f0.m1_p < 0.05
            rest_sig = np.isfinite(f1.m1_p) and f1.m1_p < 0.05
            same = np.sign(f0.m0_beta) == np.sign(f0.m1_beta)
            med = (f"{1 - f0.retained_fraction:.0%} of the total effect runs "
                   "through inflammation"
                   if np.isfinite(f0.retained_fraction) else "")
            print(f"  [{cell_type}]  {med}")
            if m1_sig and rest_sig and same:
                print("    SURVIVES conditioning and the restricted module is "
                      "still elevated.\n    The cachexia score carries "
                      "information beyond the inflammation score, and that\n"
                      "    information is not confined to the five generic "
                      "activation genes. Reportable\n    as a positive "
                      "secondary finding — subject to the mediator/confounder "
                      "limit:\n    this does NOT establish a "
                      "cachexia-specific mechanism.")
            elif not m1_sig or not same:
                print("    DOES NOT SURVIVE conditioning. The cachexia score "
                      "carries no information\n    beyond the inflammation "
                      "score. Generic myeloid activation; the cachexia line\n"
                      "    CLOSES for this compartment and is reported as "
                      "closed.")
            elif not rest_sig:
                print("    Survives conditioning but the restricted module "
                      "does not reach significance:\n    the signal is "
                      "carried by the five generic activation genes. Not "
                      "cachexia-specific.")
            else:
                print("    PARTIALLY separable. Both estimates reported, no "
                      "specificity claimed.")
    print(f"\nwrote {a.out}/conditioning.csv")


if __name__ == "__main__":
    main()
