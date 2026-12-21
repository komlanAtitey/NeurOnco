#!/usr/bin/env python3
"""S5: composition versus regulation, as an exact decomposition.

    python s5_composition_decomposition.py \
        --h5ad data_original_luca/46e0287b-….h5ad \
        --celltype-col cell_type_major \
        --require tissue=lung --require "disease=lung adenocarcinoma" \
        --gene ADRB2 \
        --out results/s5_decomposition

THE QUESTION
Is the replicated reduction of ADRB2 a reduction in per-cell expression, or a
consequence of tumour tissue containing fewer of the cell types that express
it? per-gene-result.md names composition as the leading alternative explanation
for the receptor core and says it cannot be settled in bulk.

THE IDENTITY
For any per-cell quantity averaged arithmetically, the pooled mean over an arm
is sum_c pi_c mu_c. So for a paired donor,

    Delta_pooled = sum_c pibar_c (mu_c^T - mu_c^N)      <- REGULATION
                 + sum_c (pi_c^T - pi_c^N) mubar_c      <- COMPOSITION

with pibar = (pi^T + pi^N)/2 and mubar = (mu^T + mu^N)/2. This is EXACT, not a
model: expanding the two terms gives sum pi^T mu^T - sum pi^N mu^N identically.
The script asserts it to 1e-10 per donor, so the reconstruction check is a unit
test of the implementation rather than a test of a modelling assumption.

WHY NO CELL TYPE IS EXCLUDED FROM THE SUM
A population absent from one arm has pi = 0 there, so pi*mu = 0 and its entire
contribution falls in the COMPOSITION term. That is exactly right for malignant
cells, which have no normal-arm counterpart and yield only 2 paired donors from
83,439 cells (luca-celltype-inventory-matched.md section 2): their regulation
term is undefined, their composition term is well defined, and malignant cells
replacing alveolar epithelium is precisely what the composition term measures.

The >= 10-paired-donor bar, the stage1 QC verdicts and the R-4 stress flags
govern INFERENCE about a given compartment's Delta_c. They do not govern its
presence in the sum. Dropping terms would leave an unexplained residual where
the identity gives a complete accounting; instead every term is reported with
its reliability flag, and the share of the regulation term carried by
unreliable compartments is reported as a single number.

WHAT IS NOT SETTLED BY THIS
The target quantity is the CELL-LEVEL pooled difference, not the project's
pseudobulk estimate. Those differ in normalization (log1p-CP10K per cell versus
median-of-ratios on summed counts) and in aggregation, so the decomposition
explains the cell-level quantity exactly and the pseudobulk quantity only by
analogy. R-3 established the two agree in sign for ADRB2 with all three arms
excluding zero, which is what licenses the analogy; it does not make them the
same number.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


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
    sys.exit("could not find r3_framework_comparison.py — its streaming and "
             "donor bootstrap are reused here rather than reimplemented.")

# ---------------------------------------------------------------------------
# FROZEN DECLARATIONS — fixed before the script was run on any real matrix.
# ---------------------------------------------------------------------------

IDENTITY_TOL = 1e-10     # the decomposition is exact; a larger residual is a
                         # BUG, not a finding, and the script aborts on it
B_BOOT = 2000
MIN_DONORS_INFER = 10    # per single-cell-expansion-plan.md: the bar for
                         # inference about a compartment's Delta_c

# Compartments whose Delta_c is NOT reliable, with the reason. Taken from the
# recorded results, not chosen here: stage1 QC verdicts in
# s6-matched-rederivation-result.md and stress tracking in
# s5-stress-by-celltype-result.md. Declared as data so the reliability
# accounting is auditable and so this script makes no judgement of its own.
UNRELIABLE = {
    "Monocyte": "stage1 QC FAIL (positive control z=+1.08, inapplicable to a "
                "post-mitotic compartment); stress asymmetry present",
    "Stromal": "stage1 QC FAIL (negative control z=-5.51, grid UNSTABLE); "
               "ADRB2 below the 50% detection bar (46.2%); four quantities "
               "track stress",
    "B cell": "ADRB2 tracks dissociation stress (rho=+0.535/+0.570) at n=12",
    "T cell regulatory": "ADRB2 below the 50% detection bar (41.4%)",
    "Alveolar cell type 2": "ADRB2 itself is clear (rho=+0.311) but the "
                            "compartment carries a 0.38 SD stress asymmetry "
                            "and its positive control tracks at rho=-0.717; "
                            "see s5-stress-by-celltype-result.md section 5",
}
# `other` is every dividing population plus ROS1+ healthy epithelial pooled
# (luca-celltype-inventory-matched.md section 3). It is not a cell type. It
# stays IN the accounting, because its cells exist and the identity needs them,
# but its Delta_c is never interpreted.
NOT_A_CELLTYPE = {"other"}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", type=Path, required=True)
    ap.add_argument("--celltype-col", required=True)
    ap.add_argument("--gene", action="append", required=True)
    ap.add_argument("--patient-col", default="donor_id")
    ap.add_argument("--origin-col", default="origin")
    ap.add_argument("--require", action="append", default=[])
    ap.add_argument("--out", type=Path,
                    default=Path("results/s5_decomposition"))
    # No --cache: an earlier draft accepted one and silently ignored it. The
    # cache key would have to include the gene list, so a second run with
    # different genes could not reuse it anyway. Pass every gene you want in
    # ONE invocation instead -- --gene is repeatable and the atlas is streamed
    # once per run.
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--boot", type=int, default=B_BOOT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    print("=" * 78)
    print("S5  COMPOSITION versus REGULATION — exact decomposition")
    print("=" * 78)
    print("  Delta_pooled = sum_c pibar_c (mu^T - mu^N)   [REGULATION]")
    print("               + sum_c (pi^T - pi^N) mubar_c   [COMPOSITION]")
    print("  Exact identity, asserted per donor. Every cell type is in the")
    print("  sum; reliability flags govern interpretation, not membership.")
    print(f"  genes {', '.join(a.gene)} · B = {a.boot}")

    # ---- cells: NO --min-cells filter -------------------------------------
    # The identity needs every cell in the arm. Applying a per-(donor, cell
    # type) minimum would drop cells from the pooled mean and break it.
    print(f"\n  reading obs from {a.h5ad.name}")
    obs = r3.read_obs(a.h5ad)
    keep_mask = pd.Series(True, index=obs.index)
    for s in a.require:
        c_, v = s.split("=", 1)
        allowed = {x.strip().lower() for x in v.split(",")}
        m = obs[c_].astype(str).str.lower().isin(allowed)
        print(f"    require {c_} in {sorted(allowed)}: keeps {int(m.sum()):,}")
        keep_mask &= m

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
    keep = cond_s.notna().to_numpy()
    print(f"  {int(keep.sum()):,} cells assigned to an arm "
          "(no per-cell-type minimum — the identity needs them all)")

    with __import__("h5py").File(a.h5ad, "r") as f:
        _, is_raw = r3.matrix_path(f)
        genes = r3.var_names(f, is_raw)
    order = {}
    for i, g in enumerate(genes):
        order.setdefault(g, i)
    missing = [g for g in a.gene if g not in order]
    if missing:
        sys.exit(f"genes absent from the matrix: {missing}")
    gene_idx = np.array([order[g] for g in a.gene])

    print("  streaming per-cell values")
    vals, lib, det, _ = r3.stream_cells(a.h5ad, keep, gene_idx)

    ct = obs[a.celltype_col].astype(str)[keep].to_numpy()
    dn = obs[a.patient_col].astype(str)[keep].to_numpy()
    cond = (cond_s[keep].astype(str) == "tumor").to_numpy()

    donors = sorted(set(dn))
    paired = [d for d in donors
              if (cond[dn == d]).any() and (~cond[dn == d]).any()]
    types = sorted(set(ct))
    print(f"  {len(donors)} donors, {len(paired)} with both arms, "
          f"{len(types)} cell types")

    rows, pergene = [], []
    for gi, g in enumerate(a.gene):
        y = np.log1p(vals[:, gi] / np.maximum(lib, 1.0) * r3.CELL_SCALE)
        print(f"\n{'-' * 78}\n[{g}]\n{'-' * 78}")

        comp = np.zeros(len(paired))
        reg = np.zeros(len(paired))
        obs_d = np.zeros(len(paired))
        # per-cell-type contributions, per donor, for the attribution table
        c_comp = {t: np.zeros(len(paired)) for t in types}
        c_reg = {t: np.zeros(len(paired)) for t in types}
        c_pairs = {t: 0 for t in types}
        # Cells per (donor, arm) group, kept so the attribution table can be
        # read honestly. ADDED after the first real run: because no
        # --min-cells applies (the identity needs every cell), "donors" here
        # means >= 1 cell in both arms, NOT the >= 20-cell definition used in
        # luca-celltype-inventory-matched.md. The first run showed 20 for
        # `Tumor cells` and 36 for `DC mature`, against 2 and 0 under the
        # inventory's bar -- i.e. groups of one or two cells. The identity is
        # unaffected, but a mu computed from one cell must never be read as
        # that compartment's expression level.
        c_cells = {t: [] for t in types}

        for k, d in enumerate(paired):
            md = dn == d
            tm, nm = md & cond, md & ~cond
            nT, nN = int(tm.sum()), int(nm.sum())
            for t in types:
                it, iN = tm & (ct == t), nm & (ct == t)
                piT, piN = it.sum() / nT, iN.sum() / nN
                # mu is undefined where pi == 0, but pi*mu == 0 there, so 0
                # keeps the identity exact and routes the whole contribution
                # into the composition term. This is the malignant-cell case.
                muT = y[it].mean() if it.any() else 0.0
                muN = y[iN].mean() if iN.any() else 0.0
                c_reg[t][k] = 0.5 * (piT + piN) * (muT - muN)
                c_comp[t][k] = (piT - piN) * 0.5 * (muT + muN)
                if it.any() and iN.any():
                    c_pairs[t] += 1
                    c_cells[t].append(min(int(it.sum()), int(iN.sum())))
            reg[k] = sum(c_reg[t][k] for t in types)
            comp[k] = sum(c_comp[t][k] for t in types)
            obs_d[k] = y[tm].mean() - y[nm].mean()
            resid = abs(reg[k] + comp[k] - obs_d[k])
            if resid > IDENTITY_TOL:
                sys.exit(f"IDENTITY VIOLATED for donor {d}: residual {resid:.3e}"
                         f" > {IDENTITY_TOL:.0e}. This is a bug in the "
                         "implementation, not a result. Aborting rather than "
                         "reporting a decomposition that does not add up.")

        def boot(x):
            dr = np.array([x[rng.integers(0, len(x), len(x))].mean()
                           for _ in range(a.boot)])
            return np.percentile(dr, [2.5, 97.5])

        print(f"  identity holds for all {len(paired)} donors "
              f"(max residual < {IDENTITY_TOL:.0e})")
        for lab, arr in (("observed pooled delta", obs_d),
                         ("  REGULATION term", reg),
                         ("  COMPOSITION term", comp)):
            lo, hi = boot(arr)
            print(f"  {lab:24s} {arr.mean():+.6f}  95% CI "
                  f"[{lo:+.6f}, {hi:+.6f}]")
        share = (abs(comp.mean())
                 / max(abs(comp.mean()) + abs(reg.mean()), 1e-300))
        print(f"  composition share of total |magnitude|: {share:.1%}")

        # reliability accounting on the REGULATION term only: the composition
        # term needs only cell counts and per-cell means, which no QC or
        # stress flag bears on.
        unrel = sum(abs(c_reg[t].mean()) for t in types
                    if t in UNRELIABLE or t in NOT_A_CELLTYPE)
        tot = sum(abs(c_reg[t].mean()) for t in types)
        print(f"  regulation term carried by flagged compartments: "
              f"{unrel / max(tot, 1e-300):.1%}")

        print(f"\n  {'cell type':26s} {'reg':>10s} {'comp':>10s} "
              f"{'donors':>7s} {'med.cells':>9s}  flag")
        for t in sorted(types, key=lambda z: -abs(c_reg[z].mean()
                                                  + c_comp[z].mean())):
            med = int(np.median(c_cells[t])) if c_cells[t] else 0
            flags = []
            if t in NOT_A_CELLTYPE:
                flags.append("not-a-cell-type")
            if t in UNRELIABLE:
                flags.append("UNRELIABLE")
            if c_pairs[t] < MIN_DONORS_INFER:
                flags.append(f"<{MIN_DONORS_INFER} donors")
            if med < 10:
                # a mu from fewer than ten cells is not a compartment's
                # expression level, whatever the donor count says
                flags.append(f"THIN (median {med} cells/group)")
            flag = "; ".join(flags)
            print(f"  {t:26s} {c_reg[t].mean():+10.6f} "
                  f"{c_comp[t].mean():+10.6f} {c_pairs[t]:>7d} {med:>9d}  "
                  f"{flag}")
            pergene.append({"gene": g, "cell_type": t,
                            "regulation": c_reg[t].mean(),
                            "composition": c_comp[t].mean(),
                            "donors_with_both_arms": c_pairs[t],
                            "median_cells_per_group": med, "flag": flag})

        rc_lo, rc_hi = boot(reg)
        cc_lo, cc_hi = boot(comp)
        rows.append({"gene": g, "n_donors": len(paired),
                     "observed_delta": obs_d.mean(),
                     "regulation": reg.mean(), "regulation_ci_lo": rc_lo,
                     "regulation_ci_hi": rc_hi,
                     "composition": comp.mean(), "composition_ci_lo": cc_lo,
                     "composition_ci_hi": cc_hi,
                     "composition_share": share,
                     "regulation_share_flagged": unrel / max(tot, 1e-300)})

        # pre-specified readings
        r_excl = not (rc_lo <= 0 <= rc_hi)
        c_excl = not (cc_lo <= 0 <= cc_hi)
        same = np.sign(reg.mean()) == np.sign(obs_d.mean())
        print()
        if r_excl and same and share < 0.35:
            print("  REGULATION-DOMINANT — per-cell change carries the effect; "
                  "dilution excluded\n  for this gene.")
        elif c_excl and share > 0.65:
            print("  COMPOSITION-DOMINANT — the reduction is an observation "
                  "about tumour tissue\n  architecture, a weaker claim than "
                  "receptor downregulation. Any text asserting\n  "
                  "downregulation must be rewritten.")
        else:
            print("  MIXED or INDETERMINATE — both terms reported, neither "
                  "claimed primary.\n  This is the expected outcome where the "
                  "unresolved residual is large, and is\n  not a weaker "
                  "version of either verdict.")

    pd.DataFrame(rows).to_csv(a.out / "decomposition.csv", index=False)
    pd.DataFrame(pergene).to_csv(a.out / "per_celltype.csv", index=False)

    print(f"\n{'=' * 78}\nWHAT THIS DOES NOT SETTLE\n{'=' * 78}")
    print("  Smooth muscle has 0 paired donors and is not separately resolved")
    print("  in cell_type_major; airway smooth muscle is a principal")
    print("  ADRB2-expressing tissue in lung, so its contribution is folded")
    print("  into whatever coarse compartment contains it and cannot be read")
    print("  off this table. Plan commitment 11 requires that residual be")
    print("  reported, not assumed small.")
    print(f"\nwrote {a.out}/decomposition.csv and per_celltype.csv")


if __name__ == "__main__":
    main()
