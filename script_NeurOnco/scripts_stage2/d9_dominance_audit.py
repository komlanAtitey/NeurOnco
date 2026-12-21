#!/usr/bin/env python3
"""
D9 gene-dominance audit — deterministic, no bootstrap, no re-runs.

Ledger D9 / Governance 9: a module effect is not reportable without its
dominance audit. A pathway-level claim carried by one or two genes is a
gene-level finding and must be reported as one.

WHAT THIS DOES
--------------
0. VERIFIES THE IDENTITY FIRST.  D9's measure assumes the module effect is the
   arithmetic mean of its members' effects:

       beta_M = (1/G) * sum_g beta_g

   That was verified for S6's CELL-LEVEL score, which is a linear average. The
   BULK competitive effect is a different construction -- a matched-null
   contrast -- and the identity may not hold there at all. This script tests it
   per (cohort, module) and REFUSES to compute contributions where it fails,
   rather than reporting a ratio that means nothing.

1. Contribution shares, where the identity holds:  C_g = beta_g / (G * beta_M),
   summing to 1. C_g > 1 means the gene exceeds the whole module effect and
   other members offset it.

2. Leave-one-out recomputation, read from the recorded values.

3. Dominance test: does dropping the top contributor flip the module's sign, or
   push |z| across 1.96?

GUARD, from per-gene-result.md §1
--------------------------------
Contributions are UNDEFINED for a null module. Dividing by a near-zero beta_M
produced the withdrawn "removing NGF cuts the pooled effect by 59%" verdict and
leave-one-out drops of -646%. This script refuses the whole audit for any module
with |z| < 1.96, exactly as the patched per_gene_breakdown.py does.

SAME-RUN REQUIREMENT
--------------------
beta_g and beta_M must come from the same run. per_gene.csv and
module_reference.csv are written together at the same --n-null; the canonical
module effects in results/stage1_v2 are at a different n_null and MUST NOT be
substituted for the denominator.

USAGE
    python d9_dominance_audit.py results/per_gene
    python d9_dominance_audit.py results/per_gene --out results/d9_audit
"""

import argparse
import csv
import math
import sys
from pathlib import Path

Z_NULL = 1.96          # below this the module is null and C_g is undefined
IDENTITY_TOL = 0.02    # relative tolerance on beta_M vs mean(beta_g)
Z_SIG = 1.96           # significance boundary for the dominance test


def load(path, need):
    if not path.is_file():
        sys.exit(f"missing {path}\n  (resolved: {path.resolve()})")
    with path.open(newline="") as fh:
        rd = csv.DictReader(fh)
        miss = [c for c in need if c not in (rd.fieldnames or [])]
        if miss:
            sys.exit(f"{path.name} lacks column(s) {miss}\n"
                     f"  has: {rd.fieldnames}")
        return list(rd)


def num(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("per_gene_dir", type=Path,
                    help="directory holding per_gene.csv, module_reference.csv, "
                         "leave_one_out.csv from one per_gene_breakdown run")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    d = a.per_gene_dir
    genes = load(d / "per_gene.csv",
                 ["project", "histology", "module", "gene", "effect", "z"])
    mods = load(d / "module_reference.csv",
                ["project", "histology", "module", "n_genes", "effect", "z"])
    loos = load(d / "leave_one_out.csv",
                ["project", "histology", "module", "dropped", "effect", "se"])

    gmap, lmap = {}, {}
    for r in genes:
        gmap.setdefault((r["project"], r["module"]), []).append(r)
    for r in loos:
        lmap.setdefault((r["project"], r["module"]), {})[r["dropped"]] = r

    print("=" * 78)
    print("D9 GENE-DOMINANCE AUDIT")
    print("=" * 78)
    print(f"  source: {d}  (beta_g and beta_M from this run only)")
    print(f"  identity tolerance {IDENTITY_TOL:.0%} · null guard |z| < {Z_NULL}")

    out_rows, identity_fails, audited, skipped = [], [], 0, 0

    for m in mods:
        key = (m["project"], m["module"])
        bM, zM, G = num(m["effect"]), num(m["z"]), num(m["n_genes"])
        sub = gmap.get(key, [])
        print(f"\n{'-' * 78}\n[{m['project']} · {m['module']}]  "
              f"beta_M = {bM:+.5f}  z = {zM:+.2f}  G = {int(G) if G else '?'}")

        if not sub:
            print("  no per-gene rows -> SKIPPED")
            skipped += 1
            continue

        bg = {r["gene"]: num(r["effect"]) for r in sub}
        present = {k: v for k, v in bg.items() if v is not None}
        mean_g = sum(present.values()) / len(present)

        # --- step 0: the identity -------------------------------------------
        denom = max(abs(bM), 1e-12)
        rel = abs(mean_g - bM) / denom
        print(f"  identity: mean(beta_g) = {mean_g:+.5f} vs beta_M = {bM:+.5f}"
              f"   relative difference {rel:.2%}")
        if rel > IDENTITY_TOL:
            print("  *** IDENTITY DOES NOT HOLD — contributions NOT computed. ***")
            print("      The bulk competitive effect is a matched-null contrast,")
            print("      not an arithmetic mean of per-gene effects. C_g is")
            print("      undefined here and D9 must be reformulated for this")
            print("      estimator rather than applied to it.")
            identity_fails.append(key)
            skipped += 1
            continue

        # --- null guard ------------------------------------------------------
        if zM is None or abs(zM) < Z_NULL:
            print(f"  *** MODULE IS NULL (|z| = {abs(zM):.2f} < {Z_NULL}) -> "
                  f"C1 NOT APPLICABLE. ***")
            print("      Decomposing a null divides by a near-zero denominator.")
            print("      See per-gene-result.md §1 for the withdrawn verdict this")
            print("      guard exists to prevent.")
            skipped += 1
            continue

        # --- steps 1-3 -------------------------------------------------------
        Gn = len(present)
        contrib = {g: b / (Gn * bM) for g, b in present.items()}
        order = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))
        top, ctop = order[0]
        print(f"  sum of contributions = {sum(contrib.values()):+.4f} (must be 1)")
        print(f"  {'gene':12s} {'beta_g':>10s} {'C_g':>8s}")
        for g, c in order[:6]:
            print(f"  {g:12s} {present[g]:>+10.4f} {c:>8.3f}")
        if len(order) > 6:
            print(f"  ... {len(order) - 6} more")

        loo = lmap.get(key, {}).get(top)
        verdict, b_loo, z_loo = "NO LEAVE-ONE-OUT ROW", None, None
        if loo:
            b_loo, se_loo = num(loo["effect"]), num(loo["se"])
            z_loo = (b_loo / se_loo) if (b_loo is not None and se_loo) else None
            flip = b_loo is not None and (b_loo * bM) < 0
            lost = z_loo is not None and abs(z_loo) < Z_SIG
            if flip:
                verdict = "GENE-LEVEL FINDING — sign flips without " + top
            elif lost:
                verdict = (f"GENE-LEVEL FINDING — |z| falls to {abs(z_loo):.2f} "
                           f"without {top}")
            else:
                verdict = "DISTRIBUTED — survives removal of its top contributor"
            print(f"  drop {top}: beta_M -> {b_loo:+.5f}"
                  + (f", z -> {z_loo:+.2f}" if z_loo is not None else ""))
        print(f"  VERDICT: {verdict}")

        audited += 1
        out_rows.append(dict(
            project=m["project"], histology=m["histology"], module=m["module"],
            beta_M=bM, z_M=zM, G=Gn, identity_rel_diff=rel,
            top_gene=top, top_beta=present[top], top_contribution=ctop,
            beta_M_without_top=b_loo, z_without_top=z_loo, verdict=verdict))

    print(f"\n{'=' * 78}\nSUMMARY\n{'=' * 78}")
    print(f"  audited {audited} · skipped {skipped}")
    if identity_fails:
        print(f"\n  IDENTITY FAILED for {len(identity_fails)}:")
        for p, mo in identity_fails:
            print(f"    {p} · {mo}")
        print("\n  D9 as written does not apply to this estimator. Report that,")
        print("  and do not substitute a ratio computed another way without")
        print("  deriving it from the competitive construction first.")
    gl = [r for r in out_rows if r["verdict"].startswith("GENE-LEVEL")]
    if gl:
        print(f"\n  GENE-LEVEL FINDINGS ({len(gl)}) — Governance 9 applies:")
        for r in gl:
            print(f"    {r['project']} · {r['module']}: {r['verdict']}")

    if out_rows:
        od = a.out or (d.parent / "d9_audit")
        od.mkdir(parents=True, exist_ok=True)
        p = od / "d9_dominance.csv"
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\n  wrote {p}")
    else:
        print("\n  nothing audited; no file written")

    print("""
  REMINDER: C_g measures ARITHMETIC DOMINANCE ONLY. Not statistical
  significance, not effect reliability, not biological importance, not causal
  contribution. A gene can dominate a module arithmetically while being
  individually non-significant, and the reverse.
""")


if __name__ == "__main__":
    main()
