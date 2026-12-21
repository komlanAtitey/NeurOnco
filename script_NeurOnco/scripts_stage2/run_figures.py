#!/usr/bin/env python3
"""
run_figures.py -- generate the implementation figures and record what produced them.

    python3 run_figures.py                        # figures only
    python3 run_figures.py --repo /path/to/nrp    # also recover the EDIT 10 per-cohort values
    python3 run_figures.py --outdir DIR --force

No chmod, no shell. Calls implementation_figures.py with the same interpreter that
runs this file, so the two cannot disagree about which Python or which numpy is in
use.

Exits non-zero if the environment is wrong, if the comparison-keyed seeding design
fails any of its five E4 tests, or if an output directory would be silently
overwritten. Writes RUN_MANIFEST.txt with the interpreter versions, the script
checksums and the sha256 of every output, so a figure in the manuscript can be
traced to the code and data that made it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

GENERATOR_NAME = "implementation_figures.py"
MANIFEST_NAME = "RUN_MANIFEST.txt"

# Ledger EDIT 10: the modules to recover, and the columns worth keeping.
EDIT10_MODULES = {
    "NRP_receptor", "NRP_axon_guidance", "NRP_neurotrophic",
    "negative_control_olfactory", "positive_control_proliferation",
}
EDIT10_COLUMNS = ["project", "module", "effect", "z", "p", "se_competitive",
                  "se_patient", "se_mc", "se_total", "n_null", "obs_draws"]
RUN_OF_RECORD = Path("results") / "stage1_v3_precise" / "per_cohort.csv"


def rule(title: str = "") -> None:
    print("\n" + "-" * 60)
    if title:
        print(title)


def note(msg: str) -> None:
    print(f"  {msg}")


def die(msg: str, code: int = 1) -> None:
    print(f"\nERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
def check_environment(generator: Path) -> dict[str, str]:
    rule("ENVIRONMENT")
    note(f"python      {sys.executable}")
    note(f"version     {platform.python_version()}")

    versions: dict[str, str] = {"python": platform.python_version()}
    missing = []
    for name in ("numpy", "matplotlib"):
        try:
            mod = __import__(name)
            v = getattr(mod, "__version__", "?")
            versions[name] = v
            note(f"{name:11s} {v}")
        except Exception:
            missing.append(name)
    if missing:
        die(f"{' and '.join(missing)} required but not importable by {sys.executable}.\n"
            f"     Install into this interpreter, or run this script with the one that has them.")

    if not generator.is_file():
        die(f"generator not found: {generator}\n"
            f"     It must sit beside this script. Both files were delivered together.")
    note(f"generator   {generator}")
    return versions


def guard_outdir(outdir: Path, force: bool) -> None:
    if outdir.is_dir() and any(outdir.iterdir()):
        if not force:
            die(f"output directory is not empty: {outdir}\n"
                f"     Historical outputs are never overwritten (ledger Governance 8).\n"
                f"     Pass --outdir with a new path, or --force if you intend to replace it.")
        note(f"overwriting {outdir} (--force)")
    outdir.mkdir(parents=True, exist_ok=True)


def run_generator(generator: Path, outdir: Path) -> None:
    rule("FIGURES")
    # Same interpreter as this process, so the versions reported above are the
    # versions that actually draw the figures.
    proc = subprocess.run([sys.executable, str(generator), "--outdir", str(outdir)])
    if proc.returncode != 0:
        die(f"{generator.name} exited {proc.returncode}. "
            f"Nothing downstream is run on a failed figure build.", proc.returncode)


# --------------------------------------------------------------------------- #
def recover_per_cohort(repo: Path | None, outdir: Path) -> Path | None:
    """Ledger EDIT 10. The figures cannot show per-cohort intervals; those live in
    the run of record. Recover them here so the gap closes in the same pass."""
    rule("LEDGER EDIT 10 -- per-cohort recovery")

    if repo is None:
        note("skipped: no --repo given")
        note("the manuscript's per-cohort z and empirical p stay marked as open gaps")
        return None

    src = repo / RUN_OF_RECORD
    if not src.is_file():
        note(f"NOT FOUND: {src}")
        note("check the path, and that it is the run of record rather than an archived run")
        note("(stage1_v2 is archived; its values are void -- mc-threshold-scan.md §0)")
        return None

    note(f"reading {src}")
    with src.open(newline="", encoding="utf-8") as fh:
        rdr = csv.DictReader(fh)
        if rdr.fieldnames is None:
            die(f"{src} has no header row")
        present = [c for c in EDIT10_COLUMNS if c in rdr.fieldnames]
        absent = [c for c in EDIT10_COLUMNS if c not in rdr.fieldnames]
        rows = [r for r in rdr if r.get("module") in EDIT10_MODULES]

    if not rows:
        note("no rows matched the five modules; nothing written")
        note(f"header was: {', '.join(rdr.fieldnames)}")
        return None

    dst = outdir / "per_cohort_recovered.csv"
    with dst.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=present, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    note(f"wrote {dst}  ({len(rows)} row{'' if len(rows) == 1 else 's'})")

    if absent:
        # Not an error. A column the run did not emit is a fact about the run;
        # filling it would be inventing a value, which the ledger forbids.
        note("columns not present in this run, left unfilled: " + ", ".join(absent))

    print()
    for r in rows:
        print("   {:<12s} {:<30s} eff={:>10s}  z={:>8s}  p={:>9s}".format(
            r.get("project", "?")[:12], r.get("module", "?")[:30],
            r.get("effect", "-"), r.get("z", "-"), r.get("p", "-")))
    return dst


# --------------------------------------------------------------------------- #
def write_manifest(outdir: Path, generator: Path, versions: dict[str, str],
                   repo: Path | None) -> Path:
    rule("MANIFEST")
    me = Path(__file__).resolve()
    lines = [
        "run_figures.py manifest",
        f"generated     {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} UTC",
        f"host          {platform.system()} {platform.release()} ({platform.machine()})",
        f"python        {versions['python']}  [{sys.executable}]",
        f"numpy         {versions.get('numpy', '?')}",
        f"matplotlib    {versions.get('matplotlib', '?')}",
        f"generator     {generator.name}  sha256={sha256(generator)}",
        f"runner        {me.name}  sha256={sha256(me)}",
        f"repo          {repo if repo else '<not given; EDIT 10 not run>'}",
        "",
        "outputs",
    ]
    for f in sorted(outdir.iterdir()):
        if f.name == MANIFEST_NAME or not f.is_file():
            continue
        lines.append(f"  {f.name:<40s} {sha256(f)}")

    manifest = outdir / MANIFEST_NAME
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return manifest


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", type=Path, default=here / "figures_implementation",
                    help="where figures, data and the manifest are written")
    ap.add_argument("--repo", type=Path, default=None,
                    help="repository root; enables the ledger EDIT 10 recovery")
    ap.add_argument("--force", action="store_true",
                    help="replace a non-empty output directory")
    args = ap.parse_args(argv)

    generator = here / GENERATOR_NAME
    outdir = args.outdir.expanduser().resolve()
    repo = args.repo.expanduser().resolve() if args.repo else None

    if repo is not None and not repo.is_dir():
        die(f"--repo is not a directory: {repo}")

    versions = check_environment(generator)
    guard_outdir(outdir, args.force)
    run_generator(generator, outdir)
    recovered = recover_per_cohort(repo, outdir)
    write_manifest(outdir, generator, versions, repo)

    rule()
    print(f"Done. Figures, data and manifest in: {outdir}")
    if recovered is None and repo is not None:
        print("EDIT 10 did not run; the per-cohort gap remains open.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
