#!/usr/bin/env python3
"""Why did the Visium inventory return 0 donors when snRNA returned 23?

The Visium join in `s8_inventory.py` has no donor-parsing fallback: it takes
the donor only from the SOFT record, keyed by the GSM id found in the tar
member name. Three things can break it, and this tells you which:

  A  the SOFT file did not load, or loaded zero samples
  B  the GSM ids in the tar member names do not match the SOFT keys
  C  both matched, but `parse_donor` / `parse_condition` do not recognise the
     Visium title format (snRNA uses p3..p25; the Visium series may differ)

Prints no expression statistic. Read-only.

    python3 -I diagnose_visium_meta.py \
        --visium data_geo_s7/GSE307534_RAW.tar \
        --soft GSE307534_family.soft.gz
"""
from __future__ import annotations

import argparse
import gzip
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from s8_inventory import read_soft, parse_donor, parse_condition
except ImportError:
    sys.exit("put this file next to s8_inventory.py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--visium", required=True)
    ap.add_argument("--soft", required=True)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()

    soft_path = Path(a.soft)
    print("=" * 70)
    print("A. SOFT file")
    print("=" * 70)
    print(f"  path          {soft_path}")
    print(f"  exists        {soft_path.exists()}")
    if soft_path.exists():
        print(f"  size          {soft_path.stat().st_size:,} bytes")
    else:
        print("\n  >>> CAUSE A: the file is not at that path. The script does not")
        print("      error on a missing SOFT file, it just joins against nothing.")
        return 1

    soft = read_soft(soft_path)
    print(f"  samples read  {len(soft)}")
    if not soft:
        print("\n  >>> CAUSE A: zero samples parsed. Check the first lines:")
        op = gzip.open if str(soft_path).endswith(".gz") else open
        with op(soft_path, "rt", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i >= 12:
                    break
                print("      " + line.rstrip()[:100])
        return 1

    print(f"\n  first {a.n} SOFT records:")
    for gsm in list(soft)[:a.n]:
        r = soft[gsm]
        print(f"    {gsm}")
        print(f"      title   {r['title']!r}")
        print(f"      source  {r['source']!r}")
        if r["characteristics"]:
            print(f"      charac  {r['characteristics'][:3]}")
        print(f"      -> donor={r['donor']!r}  condition={r['condition']!r}")

    n_donor = sum(1 for r in soft.values() if r["donor"])
    n_cond = sum(1 for r in soft.values() if r["condition"])
    print(f"\n  parsed donor in    {n_donor} / {len(soft)}")
    print(f"  parsed condition in {n_cond} / {len(soft)}")

    print("\n" + "=" * 70)
    print("B. tar member names and the GSM ids extracted from them")
    print("=" * 70)
    labels = []
    with tarfile.open(a.visium, mode="r:*") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith((".tar.gz", ".tgz", ".tar")):
                continue
            base = Path(m.name).name
            g = re.search(r"(GSM\d+)", base)
            labels.append((base, g.group(1) if g else None))
    print(f"  section members: {len(labels)}")
    for base, g in labels[:a.n]:
        print(f"    {base!r:<58s} -> {g!r}")

    print("\n" + "=" * 70)
    print("C. the join")
    print("=" * 70)
    keys = set(soft)
    got = [g for _, g in labels if g]
    matched = [g for g in got if g in keys]
    print(f"  members with a GSM id   {len(got)} / {len(labels)}")
    print(f"  of those, found in SOFT {len(matched)}")
    withd = [g for g in matched if soft[g]["donor"]]
    print(f"  of those, with a donor  {len(withd)}")

    print("\n  VERDICT")
    if not got:
        print("    CAUSE B: no GSM id in any member name. The join key must come")
        print("    from somewhere else -- send me the member names printed above.")
    elif not matched:
        print("    CAUSE B: GSM ids found but none is a SOFT key. Mismatched series?")
        print(f"    example member GSM {got[0]}; example SOFT key {list(keys)[0]}")
    elif not withd:
        print("    CAUSE C: the join works, but parse_donor does not recognise the")
        print("    Visium title format. snRNA uses p3..p25; this series differs.")
        print("    The titles printed in section A are what the parser must handle.")
    else:
        print(f"    Join is fine for {len(withd)} sections -- the 0 came from")
        print("    somewhere else. Send this whole output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
