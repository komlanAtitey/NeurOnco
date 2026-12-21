#!/usr/bin/env python3
"""R-4: dissociation-stress diagnostic for paired single-cell pseudobulk cohorts.

WHY THIS EXISTS
F1/F2 established that `NRP_receptor` is the most ischaemia-sensitive module
tested in GTEx lung (rho = +0.502 against ischaemic interval, FAIL), and that
`NRP_axon_guidance` is nearly as sensitive (+0.481, FAIL). Both are
stress-responsive modules, not quiet readouts of neural receptor biology.

Enzymatic dissociation for scRNA-seq induces an immediate-early stress response.
It is the single-cell analogue of warm ischaemia, and it is NOT symmetric
between arms: tumour and normal-adjacent tissue differ in cellularity, fibrosis,
and the digestion time needed to release cells, so the two arms of a paired
comparison are not stressed equivalently. Nothing in this project has tested it.

Until it is tested, a reduced receptor signal in LuCA cannot be distinguished
from a dissociation artifact — and unlike the depth confound, this one is not
addressed by cell-count matching, because it acts on per-cell expression before
any aggregation.

The bulk cohorts are unaffected. Bulk tissue is not dissociated.

WHAT IT COMPUTES
Mirrors `depth_asymmetry.py` deliberately, so the two diagnostics are read the
same way and neither invents its own conventions:

  1. Per-pair stress asymmetry: mean normalized expression of a frozen
     dissociation-stress gene set, tumour minus normal. Raw, not competitive —
     a nuisance axis should not be entangled with the null machinery it is used
     to audit, exactly as depth used raw totals.
  2. Whether that asymmetry is BOTH statistically detectable AND material.
  3. Whether each analysed module's per-pair competitive delta tracks it.
  4. Whether each named per-gene core member's per-pair difference tracks it.
  5. Detection of each core gene, reported before any test, so an undetected
     gene is recorded as NOT EVALUABLE rather than as null.

    python dissociation_stress.py --data data/luca_hist \
        --project LuCA-LUAD-epithelial-matched \
        --project LuCA-LUAD-all-matched \
        --out results/dissociation_stress

STATUS: written, never run. No LuCA matrix was available in the session that
produced it. The import surface used from stage1_histology is exactly the one
`depth_asymmetry.py` exercises (load, paired_index, cohort_modules, build_pools,
per_patient_delta, PRIMARY, SECONDARY, QC_POS) and no more.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (p / "exposure_innervation").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
from exposure_innervation.config import Config               # noqa: E402
from exposure_innervation.scoring import _expression_bins     # noqa: E402

# ---------------------------------------------------------------------------
# FROZEN DECLARATIONS. Fixed here before the diagnostic was run on any real
# matrix, in the same way D-5 membership was frozen before the depth
# diagnostic. Changing either set after seeing a result is a deviation and must
# be logged as one.
# ---------------------------------------------------------------------------

# Dissociation-associated immediate-early and heat-shock response. This is the
# conventional set used to flag digestion artifacts in droplet scRNA: AP-1
# components, early growth response, heat-shock chaperones, and the
# stress-induced phosphatase/zinc-finger genes that accompany them.
#
# It is deliberately NOT tailored to this project's modules. No member overlaps
# NRP_neurotrophic, NRP_axon_guidance, NRP_receptor or humoral_cachexia — which
# `--audit-overlap` verifies and refuses to proceed without.
STRESS_GENES = [
    "FOS", "FOSB", "JUN", "JUNB", "JUND", "EGR1", "ATF3",
    "HSPA1A", "HSPA1B", "HSPB1", "DNAJB1", "DNAJA1",
    "DUSP1", "IER2", "SOCS3", "ZFP36", "NR4A1", "KLF6", "PPP1R15A",
]

# The replicated per-gene core from per-gene-result.md: GRIA1 4/4 cohorts and
# rank 1 in every one, ADRB2 4/4, ADRB1 3/4. These are the project's finding,
# so they are tested individually rather than only inside their module.
CORE_GENES = ["GRIA1", "ADRB1", "ADRB2"]

TRACK_RHO = 0.4     # |rho| at or above which a quantity is called stress-tracking
STRESS_P = 0.05     # paired-test threshold

# MAGNITUDE threshold, fixed before any real value was seen. A paired Wilcoxon
# detects an arbitrarily small consistent shift — the depth diagnostic recorded
# a 1.3% median depth difference returning p = 8e-06 on a fixture. Significance
# is not magnitude. Asymmetry is declared only when a difference is BOTH
# detectable AND large enough to plausibly move a module score.
#
# Scale: the stress score is in normalized-expression units, so the threshold is
# standardized by the across-sample SD of the score rather than set in raw
# units, which would not transfer between cohorts.
STRESS_MAG_SD = 0.30     # |median paired difference| / SD(score), a small-to-
                         # moderate standardized shift
MIN_STRESS_GENES = 8     # below this the score is too thin to interpret


def paired_wilcoxon(x, y, min_n: int = 6):
    """Paired Wilcoxon, guarded against the degenerate cases.

    scipy raises when every difference is zero. An exactly matched axis is a
    success, not an error, so it is reported as such. Same contract as
    depth_asymmetry.paired_wilcoxon: ("test", p), ("identical", None) or
    (None, None).
    """
    d = np.asarray(x, float) - np.asarray(y, float)
    if len(d) < min_n:
        return None, None
    if np.allclose(d, 0.0):
        return "identical", None
    return "test", float(stats.wilcoxon(x, y).pvalue)


def _pstr(kind, pv):
    if kind == "test":
        return f"   Wilcoxon p = {pv:.4g}"
    if kind == "identical":
        return "   exactly matched by construction (all differences zero)"
    return ""


def _mark(r1, r2):
    """Tracking verdict, with the borderline cases named rather than hidden.

    Magnitude and significance disagree at these sample sizes (n = 26 in the
    matched epithelial cohort). Reporting only "no" when |rho| is sub-threshold
    but p < 0.05 would hide a real association behind a round number; the depth
    diagnostic made the same choice and it is kept for comparability.
    """
    tracking = abs(r1.statistic) >= TRACK_RHO or abs(r2.statistic) >= TRACK_RHO
    pmin = min(r1.pvalue, r2.pvalue)
    if tracking and pmin >= 0.05:
        return tracking, "YES* (|rho| over threshold but p >= 0.05 — borderline)"
    if not tracking and pmin < 0.05:
        return tracking, "no* (sub-threshold |rho| but p < 0.05 — borderline)"
    return tracking, ("YES" if tracking else "no")


def load_stage1():
    """Import stage1_histology so loader, pairing, pools and delta are shared."""
    here = Path(__file__).resolve().parent
    for cand in (here / "stage1_histology.py",
                 here.parent / "stage1_histology.py",
                 Path("stage1_histology.py")):
        if cand.exists():
            spec = importlib.util.spec_from_file_location("_s1", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    sys.exit("could not find stage1_histology.py — run from the directory "
             "holding it, so the pipeline's own functions are reused rather "
             "than reimplemented.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, action="append", required=True)
    ap.add_argument("--project", action="append", required=True)
    ap.add_argument("--out", type=Path,
                    default=Path("results/dissociation_stress"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--audit-overlap", action="store_true", default=True,
                    help="refuse to run if any stress gene is also a member of "
                         "an analysed module (default on; a nuisance axis "
                         "sharing genes with the quantity it audits is "
                         "circular)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s1 = load_stage1()
    cfg = Config(run_name="dissociation_stress", synthetic=False)
    seed = cfg.seed if a.seed is None else a.seed

    print("=" * 78)
    print("R-4  DISSOCIATION-STRESS DIAGNOSTIC")
    print("=" * 78)
    print("  F2 found NRP_receptor to be the most ischaemia-sensitive module")
    print("  tested (rho = +0.502). Dissociation stress is the single-cell")
    print("  analogue, and cell-count matching does not address it: it acts on")
    print("  per-cell expression before any aggregation.")
    print(f"  seed {seed} · asymmetry requires p < {STRESS_P} AND "
          f"|median diff| >= {STRESS_MAG_SD} SD · tracking |rho| >= {TRACK_RHO}")
    print(f"  stress set: {len(STRESS_GENES)} declared genes · core genes "
          f"tested individually: {', '.join(CORE_GENES)}")

    pair_rows, summary_rows, detect_rows = [], [], []
    for proj in a.project:
        root = next((r for r in a.data
                     if (r / f"{proj}.counts.tsv.gz").exists()), None)
        if root is None:
            print(f"\n[{proj}] counts not found; skipped")
            continue

        got = s1.load(proj, root, gene_order="name")
        if got is None:
            print(f"\n[{proj}] could not load; skipped")
            continue
        X, genes, meta = got                  # X: samples x genes, normalized
        ti, ni, pids = s1.paired_index(meta)
        if len(ti) < 5:
            print(f"\n[{proj}] {len(ti)} pairs — too few; skipped")
            continue

        gpos = {g: i for i, g in enumerate(genes)}
        cmods, qc_neg, _ = s1.cohort_modules(gpos)

        # ---- circularity audit ----------------------------------------------
        # A nuisance axis that shares genes with the module it audits cannot
        # distinguish artifact from signal. Checked before anything is computed.
        if a.audit_overlap:
            bad = {nm: sorted(set(STRESS_GENES) & set(mem))
                   for nm, mem in cmods.items()
                   if set(STRESS_GENES) & set(mem)}
            if bad:
                sys.exit("REFUSING TO RUN: stress genes overlap analysed "
                         f"modules: {bad}\nThe diagnostic would be circular. "
                         "Remove the overlapping genes from STRESS_GENES and "
                         "log the change as a deviation.")

        # ---- detection, reported BEFORE any test ----------------------------
        # per-gene-result.md names composition as the leading alternative for
        # the receptor core, and matching cut epithelial detected genes from
        # 5,485 to 3,927. GRIA1 is a glutamate receptor subunit and may simply
        # be absent from lung scRNA. An undetected gene is NOT EVALUABLE, never
        # null, and recording that distinction is the point of this block.
        print(f"\n{'-' * 78}")
        print(f"[{proj}]  {len(ti)} pairs, control = {qc_neg}")
        print(f"{'-' * 78}")
        print("  detection of the per-gene core (checked before any test):")
        core_eval: list[str] = []
        for g in CORE_GENES:
            if g not in gpos:
                print(f"    {g:8s} ABSENT from the matrix          "
                      "-> NOT EVALUABLE")
                detect_rows.append({"project": proj, "gene": g,
                                    "present": False, "frac_nonzero": np.nan,
                                    "evaluable": False})
                continue
            col = X[:, gpos[g]]
            frac = float(np.mean(col > 0))
            ok = frac >= 0.5
            if ok:
                core_eval.append(g)
            print(f"    {g:8s} nonzero in {frac:6.1%} of samples        "
                  f"-> {'evaluable' if ok else 'NOT EVALUABLE (<50%)'}")
            detect_rows.append({"project": proj, "gene": g, "present": True,
                                "frac_nonzero": frac, "evaluable": ok})

        # ---- the stress axis ------------------------------------------------
        sidx = np.array([gpos[g] for g in STRESS_GENES if g in gpos])
        missing = [g for g in STRESS_GENES if g not in gpos]
        if len(sidx) < MIN_STRESS_GENES:
            print(f"  only {len(sidx)} of {len(STRESS_GENES)} stress genes "
                  f"present (need {MIN_STRESS_GENES}); cohort NOT EVALUABLE "
                  "for stress")
            continue
        if missing:
            print(f"  stress set: {len(sidx)}/{len(STRESS_GENES)} genes "
                  f"present (missing: {', '.join(missing)})")

        score = X[:, sidx].mean(axis=1)
        sd = float(np.std(score, ddof=1))
        sdiff = score[ti] - score[ni]
        med = float(np.median(sdiff))
        std_mag = abs(med) / max(sd, 1e-12)

        k_s, p_s = paired_wilcoxon(score[ti], score[ni])
        sig = bool(k_s == "test" and p_s < STRESS_P)
        big = std_mag >= STRESS_MAG_SD
        asym = sig and big

        print(f"  stress score   : median paired difference = {med:+.4f} "
              f"({std_mag:.2f} SD)"
              + _pstr(k_s, p_s)
              + f"   material (>= {STRESS_MAG_SD} SD): "
              f"{'yes' if big else 'NO'}")
        print(f"  -> systematic stress asymmetry: "
              f"{'PRESENT' if asym else 'not material'}"
              + ("" if asym or not sig else
                 "  (detectable but below the magnitude\n     threshold — a "
                 "consistent shift too small to move a module score)"))

        # ---- module deltas, competitive -------------------------------------
        bins = _expression_bins(X.mean(axis=0), cfg.stage0.n_expression_bins)
        pools = s1.build_pools(X, bins, gpos, cmods)
        want = [n for n in ([s1.PRIMARY] + list(s1.SECONDARY) + [s1.QC_POS])
                if n in cmods]
        deltas = {}
        for nm in want:
            idx = np.array([gpos[g] for g in cmods[nm] if g in gpos])
            if len(idx) < 3:
                continue
            # Fresh seeded RNG per set, so sets are comparable to one another
            # rather than to their position in a sequential draw.
            rng = np.random.default_rng(seed)
            deltas[nm] = s1.per_patient_delta(X, idx, bins, pools, ti, ni, rng)

        # ---- core genes, plain paired difference ----------------------------
        # NOT a competitive delta. The matched null calibrates a SET against
        # expression-matched peers; for a single gene the construction reduces
        # to comparing one gene with its own bin, which is not the quantity
        # per-gene-result.md reports. The plain paired difference is.
        #
        # DEFECT FIXED 2026-11-18, after the first run: non-evaluable genes were
        # correlated and printed anyway. The first run reported GRIA1 at
        # rho = +0.298, p = 0.034 in the all-compartment cohort while the
        # detection block had already declared it NOT EVALUABLE at 33.1%
        # nonzero. A number that the pre-specified criterion says is
        # uninterpretable must not be printed next to numbers that are.
        for g in core_eval:
            deltas[f"gene:{g}"] = X[ti, gpos[g]] - X[ni, gpos[g]]
        for g in CORE_GENES:
            if g not in core_eval:
                print(f"  gene:{g} excluded from the tracking test — not "
                      "evaluable (see detection above)")

        print("\n  does each quantity's per-pair delta track the stress "
              "asymmetry?")
        # DEFECT FIXED 2026-11-18, after the first run: only the difference axis
        # was printed, while the verdict uses BOTH axes. In the first run
        # gene:ADRB2 in the all-compartment cohort was marked borderline on the
        # strength of the absolute-tumour-stress axis while the displayed
        # difference axis read rho = +0.066, p = 0.645 — the column that decided
        # the mark was not on screen. Both are printed now.
        #   rho(diff)  : delta vs (stress_T - stress_N), the asymmetry axis
        #   rho(T-abs) : delta vs stress_T alone. A pair can be symmetric in
        #                stress while both arms are heavily stressed, and a
        #                quantity responding to absolute stress level would be
        #                invisible on the difference axis.
        print(f"    {'quantity':30s} {'rho(diff)':>10s} {'p':>8s} "
              f"{'rho(T-abs)':>11s} {'p':>8s}  tracking")
        for nm, d in deltas.items():
            r1 = stats.spearmanr(d, sdiff)
            # Second axis: the stress score of the TUMOUR arm alone. A pair can
            # be symmetric in stress while both arms are highly stressed, and a
            # module responding to absolute stress level would be missed by the
            # difference axis alone.
            r2 = stats.spearmanr(d, score[ti])
            tracking, mark = _mark(r1, r2)
            print(f"    {nm:30s} {r1.statistic:>+10.3f} {r1.pvalue:>8.4f} "
                  f"{r2.statistic:>+11.3f} {r2.pvalue:>8.4f}  {mark}")
            summary_rows.append({
                "project": proj, "quantity": nm, "n_pairs": int(len(d)),
                "is_gene": nm.startswith("gene:"),
                "median_stress_diff": med,
                "stress_diff_sd_units": std_mag,
                "stress_diff_material": bool(big),
                "wilcoxon_p_stress": p_s if p_s is not None else np.nan,
                "stress_axis": k_s or "not tested",
                "stress_asymmetry_present": bool(asym),
                "n_stress_genes_present": int(len(sidx)),
                "rho_delta_vs_stress_diff": float(r1.statistic),
                "p_delta_vs_stress_diff": float(r1.pvalue),
                "rho_delta_vs_tumour_stress": float(r2.statistic),
                "p_delta_vs_tumour_stress": float(r2.pvalue),
                "stress_tracking": bool(tracking),
                "borderline": bool(tracking != (min(r1.pvalue, r2.pvalue) < 0.05)),
            })

        for k, pid in enumerate(pids):
            row = {"project": proj, "patient": pid,
                   "tumor_stress_score": float(score[ti[k]]),
                   "normal_stress_score": float(score[ni[k]]),
                   "stress_difference": float(sdiff[k])}
            for nm, d in deltas.items():
                row[f"delta_{nm}"] = float(d[k])
            pair_rows.append(row)

    pd.DataFrame(pair_rows).to_csv(a.out / "per_pair.csv", index=False)
    pd.DataFrame(detect_rows).to_csv(a.out / "core_gene_detection.csv",
                                     index=False)
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(a.out / "summary.csv", index=False)

    print(f"\n{'=' * 78}\nREADING (fixed before the numbers were seen)\n{'=' * 78}")
    if not len(sdf):
        print("  nothing evaluable.")
    else:
        for proj, sub in sdf.groupby("project"):
            asym = bool(sub.stress_asymmetry_present.iloc[0])
            hyp = sub[sub.quantity != s1.QC_POS]
            tracks = sorted(hyp.loc[hyp.stress_tracking, "quantity"])
            pos = sub[sub.quantity == s1.QC_POS]
            pos_tracks = bool(pos.stress_tracking.any()) if len(pos) else False
            print(f"\n  [{proj}]")
            if tracks:
                print(f"    STRESS-TRACKING: {', '.join(tracks)}")
                print("    Each quantity listed is confounded by dissociation "
                      "stress IN THIS MODALITY\n    and is reported as such. "
                      "Its BULK result is unaffected — bulk tissue is not\n"
                      "    dissociated. S5 proceeds only for the quantities "
                      "not listed.")
            elif asym:
                print("    Material stress asymmetry PRESENT, no hypothesis "
                      "quantity tracks it per\n    pair. These are not in "
                      "tension: a uniform offset cannot produce a per-pair\n"
                      "    correlation, so absence of tracking does NOT clear "
                      "stress. The offset is\n    reported and the concern "
                      "stays open.")
            else:
                print("    No material stress asymmetry and no tracking. "
                      "Dissociation stress does not\n    reach the analysed "
                      "quantities. S5 proceeds.")
            if pos_tracks:
                print("    The positive control tracks stress. Read as the "
                      "depth case was: the control\n    indexes cell state, so "
                      "tracking there is not evidence against the hypothesis\n"
                      "    quantities.")
            print("    POWER CAVEAT: at n ~ 26 (matched epithelial) the power "
                  "to detect rho = 0.4 is\n    about 55-60%, so absence of "
                  "detected tracking is weak evidence of absence —\n    the "
                  "same qualification the matched depth result carries.")
    print(f"\nwrote {a.out}/per_pair.csv, summary.csv, "
          "core_gene_detection.csv")


if __name__ == "__main__":
    main()
