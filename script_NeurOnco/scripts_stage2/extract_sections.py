#!/usr/bin/env python3
"""Extract the 56 Visium sections from GSE307534_RAW.tar into one dir each.

`s8_inventory.py` reads the archive in place; `spatial_organization.py` needs
each section on disk as a directory scanpy.read_visium can open:

    sections/<GSM>/filtered_feature_bc_matrix/{matrix,features,barcodes}
    sections/<GSM>/spatial/{tissue_positions.csv,scalefactors_json.json,...}

This bridges the two. It also handles three things that break naive extraction:

  * the nested archives were created on macOS and carry `._` AppleDouble
    resource forks, which must never be written or parsed
  * each nested archive may wrap its contents in a top-level directory, which
    read_visium will not look inside -- the layout is flattened so that
    filtered_feature_bc_matrix/ and spatial/ sit directly in <GSM>/
  * tar members can carry absolute paths or `..` components; every member is
    validated before extraction

    python3 -I extract_sections.py --tar GSE307534_RAW.tar --outdir sections
    python3 -I extract_sections.py --selftest
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
from pathlib import Path

NEEDED = ("filtered_feature_bc_matrix", "spatial")


def is_resource_fork(name: str) -> bool:
    return any(p.startswith("._") or p == ".DS_Store" for p in Path(name).parts)


def safe_members(tf: tarfile.TarFile):
    """Yield regular-file members with paths that stay inside the target dir."""
    for m in tf.getmembers():
        if not m.isfile():
            continue
        if is_resource_fork(m.name):
            continue
        p = Path(m.name)
        if p.is_absolute() or any(part == ".." for part in p.parts):
            print(f"    [skip] unsafe path in archive: {m.name}")
            continue
        yield m


def strip_wrapper(rel: Path) -> Path:
    """Drop leading directories until the path starts with a needed folder."""
    parts = list(rel.parts)
    for i, part in enumerate(parts):
        if part in NEEDED:
            return Path(*parts[i:])
    return rel                      # leave anything unrecognised where it is


def extract_one(blob: bytes, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    written, skipped = 0, 0
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
        for m in safe_members(tf):
            rel = strip_wrapper(Path(m.name))
            if not rel.parts or rel.parts[0] not in NEEDED:
                skipped += 1
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                skipped += 1
                continue
            out.write_bytes(src.read())
            written += 1
    return {"written": written, "skipped": skipped}


def verify(dest: Path) -> list[str]:
    """Return a list of problems; empty means the section is loadable."""
    bad = []
    mtx = dest / "filtered_feature_bc_matrix"
    if not mtx.is_dir():
        bad.append("no filtered_feature_bc_matrix/")
    else:
        for f in ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz"):
            if not (mtx / f).exists():
                bad.append(f"missing {f}")
    sp = dest / "spatial"
    if not sp.is_dir():
        bad.append("no spatial/")
    else:
        if not ((sp / "tissue_positions.csv").exists()
                or (sp / "tissue_positions_list.csv").exists()):
            bad.append("no tissue_positions file")
        if not (sp / "scalefactors_json.json").exists():
            bad.append("missing scalefactors_json.json")
    if any(p.name.startswith("._") for p in dest.rglob("*")):
        bad.append("AppleDouble file written")
    return bad


def run(tar_path: Path, outdir: Path) -> int:
    outdir.mkdir(parents=True, exist_ok=True)
    n_ok, n_bad = 0, 0
    with tarfile.open(tar_path, mode="r:*") as outer:
        for m in outer:
            if not m.isfile() or is_resource_fork(m.name):
                continue
            if not m.name.endswith((".tar.gz", ".tgz", ".tar")):
                continue
            base = Path(m.name).name
            g = re.search(r"(GSM\d+)", base)
            label = g.group(1) if g else base.split(".")[0]
            dest = outdir / label
            blob = outer.extractfile(m).read()
            stats = extract_one(blob, dest)
            problems = verify(dest)
            if problems:
                n_bad += 1
                print(f"  [BAD ] {label}  {'; '.join(problems)}")
            else:
                n_ok += 1
                print(f"  [ok  ] {label}  {stats['written']} files")
    print(f"\n  {n_ok} section(s) ready, {n_bad} with problems -> {outdir}")
    if n_bad:
        print("  Sections marked BAD will be skipped by spatial_organization.py.")
    return 0 if n_ok else 1


# --------------------------------------------------------------------------- #
def selftest() -> int:
    import tempfile
    fails = []

    def check(name, cond, detail=""):
        print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
        if not cond:
            fails.append(name)

    tmp = Path(tempfile.mkdtemp())

    def mk_inner(wrap: str | None) -> bytes:
        buf = io.BytesIO()
        pre = f"{wrap}/" if wrap else ""
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, data in [
                (f"{pre}filtered_feature_bc_matrix/matrix.mtx.gz", b"m"),
                (f"{pre}filtered_feature_bc_matrix/features.tsv.gz", b"f"),
                (f"{pre}filtered_feature_bc_matrix/barcodes.tsv.gz", b"b"),
                (f"{pre}spatial/tissue_positions.csv", b"p"),
                (f"{pre}spatial/scalefactors_json.json", b"{}"),
                (f"{pre}spatial/tissue_hires_image.png", b"i"),
                (f"{pre}spatial/._tissue_positions.csv", b"RESOURCE FORK"),
                (f"{pre}._filtered_feature_bc_matrix", b"RESOURCE FORK"),
            ]:
                ti = tarfile.TarInfo(name); ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        return buf.getvalue()

    outer = tmp / "RAW.tar"
    with tarfile.open(outer, mode="w") as tf:
        for gsm, wrap in (("GSM9226168", None), ("GSM9226169", "P1_LUAD")):
            d = mk_inner(wrap)
            ti = tarfile.TarInfo(f"{gsm}_P1_X.tar.gz"); ti.size = len(d)
            tf.addfile(ti, io.BytesIO(d))

    out = tmp / "sections"
    rc = run(outer, out)
    check("run returned success", rc == 0)
    check("unwrapped section extracted", not verify(out / "GSM9226168"),
          "; ".join(verify(out / "GSM9226168")))
    check("WRAPPED section flattened correctly", not verify(out / "GSM9226169"),
          "; ".join(verify(out / "GSM9226169")))
    forks = [p for p in out.rglob("*") if p.name.startswith("._")]
    check("no AppleDouble file written", not forks, f"{len(forks)} found")
    check("hires image preserved",
          (out / "GSM9226168" / "spatial" / "tissue_hires_image.png").exists())

    print("\n" + ("ALL SELFTESTS PASS" if not fails else f"{len(fails)} FAILED"))
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar"); ap.add_argument("--outdir")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.tar or not a.outdir:
        ap.error("--tar and --outdir are required (or use --selftest)")
    return run(Path(a.tar), Path(a.outdir))


if __name__ == "__main__":
    raise SystemExit(main())
