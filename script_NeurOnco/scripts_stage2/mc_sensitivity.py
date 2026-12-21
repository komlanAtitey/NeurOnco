#!/usr/bin/env python3
"""
Monte Carlo sensitivity experiment — per-scale spread of competitive estimates.

PURPOSE
-------
Unblocks `claude/mc-threshold-scan.md` §2. The project's only measurement of
Monte Carlo spread (median 0.026 on the competitive scale, stage1_histology.py
:425-428) has no recorded scale, and bulk and LuCA assay scales differ 5.5-8.7x
by positive-control delta. Two Checkpoint entries sit on opposite sides of that
ambiguity:

  entry 1  CPTAC-LUAD olfactory negative control, p = 0.054, margin 0.004
           -- a QC gate with no anchor to fall back on
  entry 2  LuCA-all NRP_receptor, -0.0643 [-0.115, -0.014], margin 0.014
           -- the fifth of the five clean analyses

This script re-runs one cohort N times varying ONLY the seed, and reports the
spread of each requested module's estimate. Run it once per scale.

WHAT VARIES, STATED PRECISELY
-----------------------------
stage1_histology.py takes a single --seed, and mc_seed is derived from it
(seed + 977), so varying --seed varies every Monte Carlo component jointly:
the null draws, the obs_reps replicates and the patient bootstrap.

That is a SUPERSET of null-draw variation. The SD reported here is therefore an
UPPER BOUND on null-side-only spread -- conservative in the direction that
matters for a sensitivity assessment, and it has the advantage of measuring the
spread of the quantity that is actually reported. It is NOT a decomposition of
the Monte Carlo error into components; isolating the null-side term would
require separate seed arguments in the pipeline, which do not exist.

Nothing else varies: same data, same cohort, same module set, same n_null, same
normalization, same filters. Only --seed and --out change.

USAGE
-----
Pass your exact production command with {seed} and {out} placeholders:

  # bulk arm -- CPTAC-LUAD, which also measures Checkpoint entry 1
  python mc_sensitivity.py \\
      --label CPTAC-LUAD-bulk \\
      --cmd 'python scripts/stage1_histology.py --data data_cptac/cptac \\
             --cohort CPTAC-LUAD=LUAD --n-null 2000 --seed {seed} --out {out}' \\
      --module NRP_receptor --module negative_control_olfactory \\
      --module positive_control_proliferation \\
      --out-root results/mc_sensitivity

  # LuCA arm -- the cohort behind Checkpoint entry 2
  python mc_sensitivity.py \\
      --label LuCA-LUAD-all \\
      --cmd '<your exact production LuCA-all command> --seed {seed} --out {out}' \\
      --module NRP_receptor \\
      --out-root results/mc_sensitivity

Use the SAME n_null as the production run being assessed. A spread measured at a
different n_null does not describe the reported result.

OUTPUT
------
Per module: n, mean, SD, min, max, range, and a confidence interval for the SD
itself -- ten replicates give roughly [0.69*SD, 1.83*SD], so the SD is an
initial sensitivity assessment and not a precise quantity. Also the mean/SD of
z and of p where those columns exist.

Writes <out-root>/<label>_replicates.csv (one row per seed) and
<out-root>/<label>_summary.csv.

Historical outputs are never touched: every run goes to its own new directory
under --out-root (ledger Governance 8).
"""

import argparse
import csv
import math
import re
import subprocess
import sys
from pathlib import Path

# Column-name candidates, in preference order. The pipeline's writers are not
# all identical, so resolve by name rather than by position and fail loudly.
COLS = {
    "module": ["module", "set", "gene_set", "name"],
    "effect": ["effect", "delta", "effect_competitive", "beta"],
    "z": ["z", "z_competitive", "zscore"],
    "p": ["p", "p_emp", "p_competitive", "pval", "p_value"],
    "se": ["se", "se_total", "se_competitive"],
    "project": ["project", "cohort"],
    "histology": ["histology", "hist"],
}

# chi-square quantiles for a two-sided 95% CI on a normal SD, df = n-1.
CHI2 = {4: (11.143, 0.484), 5: (12.833, 0.831), 6: (14.449, 1.237),
        7: (16.013, 1.690), 8: (17.535, 2.180), 9: (19.023, 2.700),
        10: (20.483, 3.247), 11: (21.920, 3.816), 14: (26.119, 5.629),
        19: (32.852, 8.907), 24: (39.364, 12.401), 29: (45.722, 16.047)}


def resolve(header, want):
    low = {c.lower().strip(): c for c in header}
    for cand in COLS[want]:
        if cand in low:
            return low[cand]
    return None


def find_rows(run_dir, modules):
    """Locate the module-level CSV in a run directory and pull the wanted rows."""
    candidates = sorted(
        [p for p in run_dir.rglob("*.csv")
         if not p.name.startswith(("per_gene", "leave_one_out", "sensitivity",
                                   "replication", "verdicts"))],
        key=lambda p: (p.name != "modules.csv", len(p.name)))
    for path in candidates:
        with path.open(newline="") as fh:
            rd = csv.DictReader(fh)
            if not rd.fieldnames:
                continue
            mcol = resolve(rd.fieldnames, "module")
            ecol = resolve(rd.fieldnames, "effect")
            if not mcol or not ecol:
                continue
            got = {}
            for r in rd:
                name = (r.get(mcol) or "").strip()
                if name in modules:
                    got[name] = {
                        "effect": r.get(ecol),
                        "z": r.get(resolve(rd.fieldnames, "z") or "", ""),
                        "p": r.get(resolve(rd.fieldnames, "p") or "", ""),
                        "se": r.get(resolve(rd.fieldnames, "se") or "", ""),
                    }
            if got:
                return path, got
    return None, {}


def fnum(s):
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def stats(xs):
    xs = [x for x in xs if x is not None]
    n = len(xs)
    if n == 0:
        return None
    mean = sum(xs) / n
    if n < 2:
        return dict(n=n, mean=mean, sd=None, lo=min(xs), hi=max(xs),
                    rng=0.0, sd_lo=None, sd_hi=None, sd_rse=None)
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    df = n - 1
    if df in CHI2:
        hi_q, lo_q = CHI2[df]
        sd_lo, sd_hi = sd * math.sqrt(df / hi_q), sd * math.sqrt(df / lo_q)
    else:
        sd_lo = sd_hi = None
    return dict(n=n, mean=mean, sd=sd, lo=min(xs), hi=max(xs),
                rng=max(xs) - min(xs), sd_lo=sd_lo, sd_hi=sd_hi,
                sd_rse=sd / math.sqrt(2 * df))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True,
                    help="name for this arm, e.g. CPTAC-LUAD-bulk")
    ap.add_argument("--cmd", required=True,
                    help="production command containing {seed} and {out}")
    ap.add_argument("--module", action="append", required=True,
                    help="module to track; repeatable")
    ap.add_argument("--out-root", type=Path, default=Path("results/mc_sensitivity"))
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--base-seed", type=int, default=20261111,
                    help="seeds are base + i*7919, recorded in the output")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the commands and exit without running")
    a = ap.parse_args()

    if "{seed}" not in a.cmd or "{out}" not in a.cmd:
        sys.exit("--cmd must contain both {seed} and {out} placeholders.\n"
                 "Pass your exact production command with those two substituted.")
    if a.replicates < 4:
        sys.exit("--replicates below 4 gives no usable spread estimate.")

    modules = set(a.module)
    seeds = [a.base_seed + i * 7919 for i in range(a.replicates)]
    root = a.out_root / a.label
    root.mkdir(parents=True, exist_ok=True)

    if a.dry_run:
        for s in seeds:
            print(a.cmd.format(seed=s, out=root / f"seed_{s}"))
        return

    print(f"{'=' * 78}\nMC SENSITIVITY — {a.label}\n{'=' * 78}")
    print(f"  {a.replicates} replicates, seeds {seeds[0]}..{seeds[-1]}")
    print(f"  tracking: {', '.join(sorted(modules))}")
    print("  NOTE: --seed varies every Monte Carlo component jointly, so the SD")
    print("        below is an UPPER BOUND on null-draw-only spread.\n")

    rows, failures = [], []
    for i, s in enumerate(seeds, 1):
        out = root / f"seed_{s}"
        if out.exists():
            print(f"  [{i}/{len(seeds)}] seed {s}: directory exists, skipping run")
        else:
            cmd = a.cmd.format(seed=s, out=out)
            print(f"  [{i}/{len(seeds)}] seed {s} ... ", end="", flush=True)
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if r.returncode != 0:
                print("FAILED")
                failures.append((s, (r.stderr or r.stdout or "")[-400:]))
                continue
            print("done")
        src, got = find_rows(out, modules)
        if not got:
            failures.append((s, f"no module rows found under {out}"))
            continue
        for mod, v in got.items():
            rows.append(dict(label=a.label, seed=s, module=mod, source=str(src),
                             **v))

    if failures:
        print(f"\n  {len(failures)} replicate(s) did not yield rows:")
        for s, msg in failures:
            print(f"    seed {s}: {msg.strip()[:200]}")

    if not rows:
        sys.exit("\nNo results collected. Nothing written. Check --cmd and the "
                 "module names against your production output.")

    rep_path = root.parent / f"{a.label}_replicates.csv"
    with rep_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'-' * 78}\nSPREAD\n{'-' * 78}")
    summary = []
    for mod in sorted(modules):
        sub = [r for r in rows if r["module"] == mod]
        if not sub:
            print(f"\n  {mod}: not present in any replicate")
            continue
        print(f"\n  {mod}  ({len(sub)} replicates)")
        for q in ("effect", "z", "p"):
            st = stats([fnum(r[q]) for r in sub])
            if st is None:
                continue
            line = (f"    {q:7s} mean {st['mean']:+.5f}   "
                    f"range [{st['lo']:+.5f}, {st['hi']:+.5f}]  "
                    f"width {st['rng']:.5f}")
            if st["sd"] is not None:
                line += f"\n    {'':7s} SD   {st['sd']:.5f}"
                if st["sd_lo"] is not None:
                    line += f"   95% CI [{st['sd_lo']:.5f}, {st['sd_hi']:.5f}]"
                line += f"   (SE of SD {st['sd_rse']:.5f})"
            print(line)
            summary.append(dict(label=a.label, module=mod, quantity=q,
                                n=st["n"], mean=st["mean"], sd=st["sd"],
                                min=st["lo"], max=st["hi"], range=st["rng"],
                                sd_ci_lo=st["sd_lo"], sd_ci_hi=st["sd_hi"],
                                sd_se=st["sd_rse"]))

    sum_path = root.parent / f"{a.label}_summary.csv"
    with sum_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"\n  wrote {rep_path}")
    print(f"  wrote {sum_path}")
    print(f"""
{'-' * 78}
HOW TO READ THIS
{'-' * 78}
  Compare the `effect` SD against the margin of the quantity being assessed:

    Checkpoint entry 1  CPTAC-LUAD negative control, margin 0.004 on p
                        -> use the `p` SD for negative_control_olfactory
    Checkpoint entry 2  LuCA-all NRP_receptor, margin 0.014 on the effect
                        -> use the `effect` SD for NRP_receptor, LuCA arm

  With {a.replicates} replicates the SD's own 95% CI spans roughly a factor of
  2.7, so read the CI's UPPER bound against the margin, not the point estimate.
  A margin inside that upper bound is not certified; a margin well outside it is.

  This measures spread, not bias. It cannot tell you the estimate is correct --
  only how much of its reported precision is Monte Carlo noise.
""")


if __name__ == "__main__":
    main()
