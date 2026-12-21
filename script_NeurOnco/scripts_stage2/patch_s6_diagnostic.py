#!/usr/bin/env python3
"""
Add a --diagnostic-gene flag to s6_cachexia_conditioning.py.

Writes a NEW file; the original is never modified, so the S6 run of record stays
byte-identical and the confirmatory rows can be compared against it.

The three edits:
  1. a new --diagnostic-gene argparse option (repeatable)
  2. extra `diag:<gene>` single-gene outcomes appended to `targets`
  3. a `confirmatory` column in every CSV row

NAMED_GENES is NOT touched. The declared 8-test BH family was built on it, and
editing it would silently redefine that family. `diag:` rows are excluded from
BH by their prefix.

Usage:
    python patch_s6_diagnostic.py scripts_stage2/s6_cachexia_conditioning.py
    # -> writes scripts_stage2/s6_cachexia_conditioning_diag.py

Every anchor must match EXACTLY ONCE. If one matches zero times or more than
once the script aborts without writing, and reports which. That is the point:
a patch that cannot locate its target unambiguously must not guess.
"""

import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Anchor 2: the targets block, verbatim from the source.
# ---------------------------------------------------------------------------

TARGETS_OLD = '''        targets = dict(outcomes)
        for g in NAMED_GENES:
            if g in col:
                targets[f"gene:{g}"] = [g]
'''

TARGETS_NEW = '''        targets = dict(outcomes)
        for g in NAMED_GENES:
            if g in col:
                targets[f"gene:{g}"] = [g]
        # Diagnostic single-gene outcomes. Reported OUTSIDE the confirmatory
        # BH family: the `diag:` prefix excludes them by construction, and the
        # `confirmatory` CSV column records it. These describe the per-gene
        # structure of a module score; they cannot change a module verdict.
        for g in {ARGS}.diagnostic_gene:
            if g not in col:
                print(f"  diag:{g:<17s} not in streamed gene set -> SKIPPED")
                continue
            if f"gene:{g}" in targets:
                print(f"  diag:{g:<17s} already a confirmatory outcome -> SKIPPED")
                continue
            targets[f"diag:{g}"] = [g]
'''

# ---------------------------------------------------------------------------
# Anchor 3: the first line of the rows.append dict, verbatim.
# ---------------------------------------------------------------------------

ROW_OLD = '''                "cell_type": cell_type, "outcome": name,
'''

ROW_NEW = '''                "cell_type": cell_type, "outcome": name,
                "confirmatory": not name.startswith("diag:"),
'''

# ---------------------------------------------------------------------------
# Anchor 1 is discovered, not assumed: the parser and args variable names are
# read out of the file rather than hardcoded.
# ---------------------------------------------------------------------------

PARSE_RE = re.compile(r"^([ \t]*)(\w+)\s*=\s*(\w+)\.parse_args\(\s*\)\s*$", re.M)

ADD_ARG = '''{IND}{AP}.add_argument("--diagnostic-gene", action="append", default=[],
{IND}                {PAD}help="extra single-gene outcome, reported OUTSIDE the "
{IND}                {PAD}     "confirmatory BH family. Diagnostic only: these "
{IND}                {PAD}     "rows carry confirmatory=False and a diag: prefix, "
{IND}                {PAD}     "and must never be added to the declared family.")
'''


def fail(msg):
    sys.exit(f"ABORTED, nothing written: {msg}")


def expect_once(hay, needle, label):
    n = hay.count(needle)
    if n != 1:
        fail(f"anchor {label!r} matched {n} times, expected exactly 1.\n"
             f"         The source has changed since this patch was written. "
             f"Re-grep and rebuild the anchor rather than loosening it.")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    if not src.is_file():
        fail(f"{src} not found (resolved: {src.resolve()})")

    text = src.read_text()
    out = src.with_name(src.stem + "_diag" + src.suffix)
    if out.exists():
        fail(f"{out} already exists. Remove it first; refusing to overwrite a "
             f"file that may itself be a run of record.")

    # --- discover parser / args names -------------------------------------
    hits = PARSE_RE.findall(text)
    if len(hits) != 1:
        fail(f"found {len(hits)} `X = Y.parse_args()` lines, expected exactly 1")
    indent, args_var, ap_var = hits[0]

    adds = len(re.findall(rf"\b{re.escape(ap_var)}\.add_argument\(", text))
    if adds == 0:
        fail(f"discovered parser {ap_var!r} but it has no .add_argument calls; "
             f"the discovery is wrong")

    print(f"  discovered: parser={ap_var!r}  args={args_var!r}  "
          f"({adds} existing options)")

    # --- edit 1: insert the new option before parse_args ------------------
    pad = " " * (len(ap_var) + 1)
    add_arg = ADD_ARG.format(IND=indent, AP=ap_var, PAD=pad)
    m = PARSE_RE.search(text)
    text = text[:m.start()] + add_arg + text[m.start():]
    print(f"  [1/3] inserted --diagnostic-gene before "
          f"`{args_var} = {ap_var}.parse_args()`")

    # --- edit 2: the targets block ----------------------------------------
    expect_once(text, TARGETS_OLD, "targets block")
    text = text.replace(TARGETS_OLD,
                        TARGETS_NEW.replace("{ARGS}", args_var))
    print("  [2/3] appended diag: outcomes to the targets block")

    # --- edit 3: the confirmatory column ----------------------------------
    expect_once(text, ROW_OLD, "rows.append first line")
    text = text.replace(ROW_OLD, ROW_NEW)
    print("  [3/3] added the confirmatory column")

    # --- syntax check before writing --------------------------------------
    try:
        compile(text, str(out), "exec")
    except SyntaxError as e:
        fail(f"patched source does not compile: {e}")

    out.write_text(text)
    print(f"\nwrote {out}")
    print(f"{src} is UNCHANGED.\n")
    print("Next:")
    print(f"  diff {src} {out}      # should show exactly the 3 edits above")
    print("  then re-run with --diagnostic-gene and compare confirmatory rows")
    print("  against the existing conditioning.csv. Any numeric divergence in a")
    print("  confirmatory row means the patch reached the estimator -- stop and")
    print("  do not read the diagnostic rows.")


if __name__ == "__main__":
    main()
