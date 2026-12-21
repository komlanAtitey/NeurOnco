#!/usr/bin/env python3
"""
Seed the bootstrap per outcome in s6_cachexia_conditioning*.py.

WHY
---
`rng` is one generator consumed sequentially across every (cell_type, outcome).
So the bootstrap draws an outcome receives depend on how many outcomes were
evaluated before it. Adding four --diagnostic-gene outcomes to cDC2 shifted the
RNG state before Macrophage alveolar was reached, and its confirmatory CIs and
p-values moved -- while every beta and every donor-level anchor stayed
bit-identical. The estimator was never touched; only the Monte Carlo draws were.

Measured consequence in that run: MacAlv cachexia_full M0 CI went from
[+0.00013, +0.03381] to [-0.00060, +0.03406]. The same data and the same point
estimate, on opposite sides of zero, from RNG state alone.

WHAT THIS DOES
--------------
Derives each outcome's seed from a stable hash of (cell_type, outcome name), so
M0 and M1 for a given outcome always receive the same draws regardless of which
other outcomes are in the run or what order they are processed in. Adding an
outcome becomes incapable of moving another outcome's interval.

NOTE: this changes every CI and p relative to the existing run of record. That is
unavoidable -- those values were a function of outcome ordering, which is not a
property of the data. Betas and donor anchors are unaffected and must still match
exactly; that is the check.

It does NOT change B_BOOT. At B = 2000 the Monte Carlo SE of a bootstrap p near
0.05 is about 0.005, so thresholds remain unstable at the third decimal. Raising
B is a project-level decision because it moves every reported interval.

Writes a NEW file; the input is never modified.

Usage:
    python patch_s6_reseed.py scripts_stage2/s6_cachexia_conditioning_diag.py
    python patch_s6_reseed.py <src> -o <dst>
"""

import re
import sys
from pathlib import Path

# Anchor: the two fit calls, verbatim.
FITS_OLD = '''            m0 = fit(y, Z0, dc2, nd, rng)
            m1 = fit(y, Z1, dc2, nd, rng)
'''

FITS_NEW = '''            # Per-outcome bootstrap seeding. The shared sequential `rng`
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
'''

IMPORT_LINE = "import hashlib as _hashlib\n"

# Insert the import after the last top-level `import`/`from` line in the
# first 120 lines, which keeps it above every use without guessing at the
# file's header layout.
IMPORT_RE = re.compile(r"^(?:import|from)\s+\S+", re.M)


def fail(msg):
    sys.exit(f"ABORTED, nothing written: {msg}")


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        sys.exit(__doc__)
    src = Path(argv[0])
    out = None
    if len(argv) == 3 and argv[1] == "-o":
        out = Path(argv[2])
    elif len(argv) != 1:
        sys.exit(__doc__)

    if not src.is_file():
        fail(f"{src} not found (resolved: {src.resolve()})")
    text = src.read_text()
    if out is None:
        out = src.with_name(src.stem + "_reseed" + src.suffix)
    if out.exists():
        fail(f"{out} already exists; refusing to overwrite.")

    if "_hashlib" in text:
        fail("the source already references _hashlib -- it looks patched.")

    n = text.count(FITS_OLD)
    if n != 1:
        fail(f"the m0/m1 fit block matched {n} times, expected exactly 1.\n"
             f"         Re-grep for 'm0 = fit' and rebuild the anchor rather "
             f"than loosening it.")

    # --- insert the import ------------------------------------------------
    head_end = 0
    for m in IMPORT_RE.finditer(text):
        if text.count("\n", 0, m.start()) > 120:
            break
        head_end = text.index("\n", m.end()) + 1
    if head_end == 0:
        fail("found no top-level import lines in the first 120 lines")
    text = text[:head_end] + IMPORT_LINE + text[head_end:]
    print(f"  [1/2] inserted {IMPORT_LINE.strip()!r}")

    # --- replace the fit calls -------------------------------------------
    text = text.replace(FITS_OLD, FITS_NEW)
    print("  [2/2] seeded m0/m1 per (cell_type, outcome)")

    try:
        compile(text, str(out), "exec")
    except SyntaxError as e:
        fail(f"patched source does not compile: {e}")

    out.write_text(text)
    print(f"\nwrote {out}")
    print(f"{src} is UNCHANGED.\n")
    print("Check after re-running -- betas and donor anchors must be identical,")
    print("CIs and p-values are EXPECTED to move:")
    print("""
python - <<'EOF'
import csv
K_DET = ['m0_beta','m1_beta','donor_delta','donor_wilcoxon_p','detection_frac']
K_MC  = ['m0_p','m1_p','m0_ci_lo','m0_ci_hi','m1_ci_lo','m1_ci_hi']
def load(p):
    return {(r['cell_type'], r['outcome']): r
            for r in csv.DictReader(open(p))}
a = load('results/s6_conditioning/conditioning.csv')
b = load('results/s6_conditioning_reseed/conditioning.csv')
bad = 0
for k in sorted(set(a) & set(b)):
    for c in K_DET:
        if a[k][c] != b[k][c]:
            print('DETERMINISTIC DIVERGENCE', k, c, a[k][c], b[k][c]); bad += 1
print('deterministic columns identical' if not bad else
      f'{bad} deterministic divergences -- STOP, the patch reached the estimator')
for k in sorted(set(a) & set(b)):
    d = [c for c in K_MC if a[k][c] != b[k][c]]
    if d:
        print('  MC moved:', k, ','.join(d))
EOF
""")


if __name__ == "__main__":
    main()
