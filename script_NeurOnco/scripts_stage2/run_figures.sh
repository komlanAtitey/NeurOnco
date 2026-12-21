#!/usr/bin/env bash
# run_figures.sh -- generate the implementation figures and record what produced them.
#
#   ./run_figures.sh                     # figures only
#   ./run_figures.sh --repo /path/to/nrp # also recover the ledger EDIT 10 per-cohort values
#   ./run_figures.sh --outdir DIR --force
#
# Exits non-zero if the environment is wrong, if the comparison-keyed seeding design
# fails any of its five E4 tests, or if an output directory would be silently
# overwritten. Writes RUN_MANIFEST.txt with the interpreter versions, the script
# checksums and the sha256 of every output, so a figure in the manuscript can be
# traced to the code and data that made it.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GENERATOR="${SCRIPT_DIR}/implementation_figures.py"
OUTDIR="${SCRIPT_DIR}/figures_implementation"
REPO=""
FORCE=0

die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
note() { printf '  %s\n' "$*"; }
rule() { printf '\n%s\n' "------------------------------------------------------------"; }

trap 'die "failed at line ${LINENO}: ${BASH_COMMAND}"' ERR

while [[ $# -gt 0 ]]; do
  case "$1" in
    --outdir) [[ $# -ge 2 ]] || die "--outdir needs a value"; OUTDIR="$2"; shift 2 ;;
    --repo)   [[ $# -ge 2 ]] || die "--repo needs a value";   REPO="$2";   shift 2 ;;
    --force)  FORCE=1; shift ;;
    -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown argument: $1  (try --help)" ;;
  esac
done

# ---------------------------------------------------------------- environment
rule; echo "ENVIRONMENT"

command -v python3 >/dev/null 2>&1 || die "python3 not found on PATH"
PY="$(command -v python3)"
note "python3     ${PY}"
note "version     $("${PY}" -c 'import platform;print(platform.python_version())')"

"${PY}" - <<'EOF' || die "numpy and matplotlib are both required; install them before running"
import sys
missing = []
for m in ("numpy", "matplotlib"):
    try:
        mod = __import__(m)
        print(f"  {m:11s} {mod.__version__}")
    except Exception:
        missing.append(m)
if missing:
    print("  MISSING: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
EOF

[[ -f "${GENERATOR}" ]] || die "generator not found: ${GENERATOR}"
note "generator   ${GENERATOR}"

# ---------------------------------------------------------------- output dir
if [[ -d "${OUTDIR}" ]] && [[ -n "$(ls -A "${OUTDIR}" 2>/dev/null)" ]]; then
  if [[ "${FORCE}" -eq 0 ]]; then
    die "output directory is not empty: ${OUTDIR}
     Historical outputs are never overwritten (ledger Governance 8).
     Pass --outdir with a new path, or --force if you intend to replace it."
  fi
  note "overwriting ${OUTDIR} (--force)"
fi
mkdir -p "${OUTDIR}"

# ---------------------------------------------------------------- figures
rule; echo "FIGURES"
"${PY}" "${GENERATOR}" --outdir "${OUTDIR}"

# ------------------------------------------- ledger EDIT 10: per-cohort values
# The figures cannot show per-cohort intervals; those live in the run of record.
# When the repository is given, recover them here so the gap closes in the same
# pass rather than being carried forward again.
rule; echo "LEDGER EDIT 10 -- per-cohort recovery"

if [[ -z "${REPO}" ]]; then
  note "skipped: no --repo given"
  note "the manuscript's per-cohort z and empirical p stay marked as open gaps"
else
  PER_COHORT="${REPO}/results/stage1_v3_precise/per_cohort.csv"
  if [[ ! -f "${PER_COHORT}" ]]; then
    note "NOT FOUND: ${PER_COHORT}"
    note "check the path, and that it is the run of record rather than an archived run"
  else
    note "reading ${PER_COHORT}"
    "${PY}" -I - "${PER_COHORT}" "${OUTDIR}/per_cohort_recovered.csv" <<'EOF'
import csv, sys

src, dst = sys.argv[1], sys.argv[2]
WANT = {"NRP_receptor", "NRP_axon_guidance", "NRP_neurotrophic",
        "negative_control_olfactory", "positive_control_proliferation"}
KEEP = ["project", "module", "effect", "z", "p", "se_competitive",
        "se_patient", "se_mc", "se_total", "n_null", "obs_draws"]

with open(src, newline="", encoding="utf-8") as fh:
    rdr = csv.DictReader(fh)
    if rdr.fieldnames is None:
        sys.exit("per_cohort.csv has no header row")
    present = [c for c in KEEP if c in rdr.fieldnames]
    absent = [c for c in KEEP if c not in rdr.fieldnames]
    rows = [r for r in rdr if r.get("module") in WANT]

if not rows:
    sys.exit(f"no rows matched the five modules; header was: {rdr.fieldnames}")

with open(dst, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=present, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

print(f"  wrote {dst}  ({len(rows)} rows)")
if absent:
    # Not an error: a column the run did not emit is a fact about the run, and
    # inventing it is exactly what the ledger forbids.
    print("  columns not present in this run, left unfilled: " + ", ".join(absent))
for r in rows:
    print("   {:<12s} {:<30s} eff={:>9s}  z={:>8s}  p={:>9s}".format(
        r.get("project", "?"), r.get("module", "?"),
        r.get("effect", "-"), r.get("z", "-"), r.get("p", "-")))
EOF
  fi
fi

# ---------------------------------------------------------------- manifest
rule; echo "MANIFEST"

sha() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

MANIFEST="${OUTDIR}/RUN_MANIFEST.txt"
{
  echo "run_figures.sh manifest"
  echo "generated     $(date -u '+%Y-%m-%dT%H:%M:%SZ') UTC"
  echo "host          $(uname -sr)"
  echo "python        $("${PY}" -c 'import platform;print(platform.python_version())')"
  "${PY}" -c 'import numpy,matplotlib;print(f"numpy         {numpy.__version__}\nmatplotlib    {matplotlib.__version__}")'
  echo "generator     $(basename "${GENERATOR}")  sha256=$(sha "${GENERATOR}")"
  echo "runner        $(basename "${BASH_SOURCE[0]}")  sha256=$(sha "${BASH_SOURCE[0]}")"
  echo "repo          ${REPO:-<not given; EDIT 10 not run>}"
  echo
  echo "outputs"
  for f in "${OUTDIR}"/*; do
    [[ "$(basename "$f")" == "RUN_MANIFEST.txt" ]] && continue
    printf '  %-40s %s\n' "$(basename "$f")" "$(sha "$f")"
  done
} > "${MANIFEST}"

cat "${MANIFEST}"
rule
echo "Done. Figures, data and manifest in: ${OUTDIR}"
