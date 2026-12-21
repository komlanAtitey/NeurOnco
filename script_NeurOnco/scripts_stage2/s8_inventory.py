#!/usr/bin/env python3
"""Stage 0 -- inventory of the GEO archives. No expression statistic.

Establishes the real design before anything is loaded or declared:

  * every section in GSE307534 (there are 56, not 4) with its donor,
    condition, spot count and in-tissue spot count
  * every sample in GSE308103 with its donor, condition and barcode count
  * the probe panel: are the declared targets present, and are there any
    MT- genes at all (the answer decides whether mitochondrial QC exists)

Handles both documented archive traps:

  1. `._`-prefixed macOS AppleDouble resource forks in spatial/, which a
     naive glob will try to parse
  2. GSE308103's `*.raw_counts.mtx.txt.gz`, which despite the name is NOT
     MatrixMarket but a dense gene x barcode TSV whose first line is the
     barcode header

Standard library only -- no scanpy, no pandas, no network. Runs today.

    python3 -I s8_inventory.py --visium data/gse307534/raw/GSE307534_RAW.tar \\
                               --snrna  data/gse308103/raw/GSE308103_RAW.tar \\
                               --soft-visium data/gse307534/metadata/GSE307534_family.soft.gz \\
                               --outdir results/inventory
    python3 -I s8_inventory.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
import sys
import tarfile
from pathlib import Path

# The declared targets, from the manuscript's module definitions.
TARGETS = ["GRIA1", "ADRB1", "ADRB2", "NGF", "ARTN", "GDNF", "NRTN",
           "GDF15", "IL6", "IL11", "IL1B", "TNF", "CSF3", "LIF", "INHBA",
           "TGFB1", "SPP1", "PRF1", "GZMB", "GZMK"]

APPLEDOUBLE = "._"
CONDITIONS = ("normal", "aah", "ais", "mia", "luad")


# --------------------------------------------------------------------------- #
def is_resource_fork(name: str) -> bool:
    """True for macOS AppleDouble files, which must never be parsed."""
    return any(part.startswith(APPLEDOUBLE) for part in Path(name).parts)


def parse_condition(text: str) -> str | None:
    """Longest-match condition from a sample title or source name.

    GSE308103 uses `normal`, `normal1`, `aah`, `aah1`, `ais`, `ais1`, `mia`,
    `luad`, `luad1`. The trailing digit is a replicate marker, not a distinct
    condition, so it is stripped. Matching is longest-first so that `normal`
    is not shadowed by a shorter token.
    """
    t = text.lower()
    for c in sorted(CONDITIONS, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){c}\d?(?![a-z])", t):
            return c
    return None


def parse_donor(text: str) -> str | None:
    """Donor id, normalised to p<N>.

    The two series write the same donor numbering in different formats, and a
    parser that handles only one of them silently returns no donors at all:

      GSE308103 snRNA   `p3` .. `p25`            (sample titles and filenames)
      GSE307534 Visium  `patient 1` .. `patient 25` in SOFT titles,
                        `P1` .. `P25` in tar member names

    Both normalise to lowercase `p<N>` with leading zeros stripped, so the two
    series join on donor. Per `s7-verification-report.md` section 6 the
    numbering is shared: snRNA covers p3-p25, Visium p1-p25, 23 donors common.
    """
    t = text.lower()
    m = re.search(r"patient\s*#?\s*(\d{1,2})(?![0-9])", t)
    if m:
        return f"p{int(m.group(1))}"
    m = re.search(r"(?<![a-z0-9])p[\s_-]*(\d{1,2})(?![0-9])", t)
    if m:
        return f"p{int(m.group(1))}"
    return None


# --------------------------------------------------------------------------- #
def read_soft(path: Path) -> dict[str, dict]:
    """GSM -> {title, source, characteristics[], donor, condition}."""
    out, cur = {}, None
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("^SAMPLE"):
                cur = line.split("=", 1)[1].strip()
                out[cur] = {"title": "", "source": "", "characteristics": []}
            elif cur and line.startswith("!Sample_title"):
                out[cur]["title"] = line.split("=", 1)[1].strip()
            elif cur and line.startswith("!Sample_source_name_ch1"):
                out[cur]["source"] = line.split("=", 1)[1].strip()
            elif cur and line.startswith("!Sample_characteristics_ch1"):
                out[cur]["characteristics"].append(line.split("=", 1)[1].strip())
    for gsm, rec in out.items():
        blob = " ".join([rec["title"], rec["source"]] + rec["characteristics"])
        rec["donor"] = parse_donor(blob)
        rec["condition"] = parse_condition(blob)
    return out


# --------------------------------------------------------------------------- #
def _members(tf: tarfile.TarFile):
    for m in tf.getmembers():
        if m.isfile() and not is_resource_fork(m.name):
            yield m


def _text_lines(tf: tarfile.TarFile, m: tarfile.TarInfo):
    data = tf.extractfile(m).read()
    if m.name.endswith(".gz"):
        data = gzip.decompress(data)
    return data.decode("utf-8", errors="replace").splitlines()


def inspect_visium_section(blob: bytes, label: str) -> dict:
    """One nested per-section .tar.gz -> features, spots, in-tissue spots."""
    rec = {"section": label, "n_features": 0, "n_barcodes": 0,
           "n_spots_in_tissue": 0, "has_hires_image": False,
           "has_scalefactors": False, "positions_file": "",
           "resource_forks_skipped": 0, "targets_present": 0,
           "targets_missing": "", "n_mt_features": 0}
    present = set()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
        rec["resource_forks_skipped"] = sum(
            1 for m in tf.getmembers() if m.isfile() and is_resource_fork(m.name))
        for m in _members(tf):
            base = Path(m.name).name
            if base.startswith("features"):
                for ln in _text_lines(tf, m):
                    if not ln.strip():
                        continue
                    sym = ln.split("\t")[1] if "\t" in ln else ln.strip()
                    rec["n_features"] += 1
                    if sym.upper().startswith("MT-"):
                        rec["n_mt_features"] += 1
                    if sym.upper() in TARGETS:
                        present.add(sym.upper())
            elif base.startswith("barcodes"):
                rec["n_barcodes"] = sum(1 for ln in _text_lines(tf, m) if ln.strip())
            elif base in ("tissue_positions.csv", "tissue_positions_list.csv"):
                # prefer the modern file; record which one was used
                if rec["positions_file"] != "tissue_positions.csv":
                    rec["positions_file"] = base
                    n = 0
                    for ln in _text_lines(tf, m):
                        parts = ln.split(",")
                        if len(parts) >= 2 and parts[1].strip() in ("1", "in_tissue"):
                            if parts[1].strip() == "1":
                                n += 1
                    rec["n_spots_in_tissue"] = n
            elif base == "scalefactors_json.json":
                rec["has_scalefactors"] = True
            elif base.endswith(("hires_image.png", "lowres_image.png")):
                rec["has_hires_image"] = True
    rec["targets_present"] = len(present)
    rec["targets_missing"] = ";".join(sorted(set(TARGETS) - present))
    return rec


def inventory_visium(tar_path: Path, soft: dict[str, dict]) -> list[dict]:
    rows = []
    with tarfile.open(tar_path, mode="r:*") as outer:
        for m in _members(outer):
            if not m.name.endswith((".tar.gz", ".tgz", ".tar")):
                continue
            gsm = re.search(r"(GSM\d+)", Path(m.name).name)
            label = gsm.group(1) if gsm else Path(m.name).name
            rec = inspect_visium_section(outer.extractfile(m).read(), label)
            meta = soft.get(label, {})
            # Fall back to the member filename when SOFT gives nothing. The
            # snRNA path already did this; the Visium path did not, so a
            # metadata-format mismatch presented as "0 donors" rather than as
            # an error. Names look like GSM9226168_P1_AAH.tar.gz and carry
            # both fields.
            base = Path(m.name).name
            rec["donor"] = meta.get("donor") or parse_donor(base) or ""
            rec["condition"] = meta.get("condition") or parse_condition(base) or ""
            rec["title"] = meta.get("title", "")
            rec["donor_source"] = ("soft" if meta.get("donor")
                                   else ("filename" if rec["donor"] else "none"))
            rows.append(rec)
    return rows


# --------------------------------------------------------------------------- #
def inspect_snrna_sample(blob: bytes, label: str) -> dict:
    """GSE308103's dense gene x barcode TSV -- NOT MatrixMarket.

    Line 1 is the barcode header; every later line is SYMBOL + counts. The
    whole file is never materialised: only the header and the leading field
    of each subsequent line are read.
    """
    rec = {"sample": label, "n_barcodes": 0, "n_genes": 0,
           "targets_present": 0, "targets_missing": "", "n_mt_features": 0,
           "format_ok": False}
    present = set()
    with gzip.open(io.BytesIO(blob), "rt", errors="replace") as fh:
        header = fh.readline()
        if header.lstrip().startswith("%%MatrixMarket"):
            rec["format_ok"] = False
            rec["targets_missing"] = "FILE IS REAL MatrixMarket -- revisit loader"
            return rec
        rec["n_barcodes"] = len([c for c in header.rstrip("\n").split("\t") if c.strip()])
        for ln in fh:
            sym = ln.split("\t", 1)[0].strip()
            if not sym:
                continue
            rec["n_genes"] += 1
            if sym.upper().startswith("MT-"):
                rec["n_mt_features"] += 1
            if sym.upper() in TARGETS:
                present.add(sym.upper())
    rec["format_ok"] = rec["n_genes"] > 0
    rec["targets_present"] = len(present)
    rec["targets_missing"] = ";".join(sorted(set(TARGETS) - present))
    return rec


def inventory_snrna(tar_path: Path, soft: dict[str, dict]) -> list[dict]:
    rows = []
    with tarfile.open(tar_path, mode="r:*") as outer:
        for m in _members(outer):
            if not m.name.endswith(".gz"):
                continue
            gsm = re.search(r"(GSM\d+)", Path(m.name).name)
            label = gsm.group(1) if gsm else Path(m.name).name
            rec = inspect_snrna_sample(outer.extractfile(m).read(), label)
            meta = soft.get(label, {})
            blob = " ".join([meta.get("title", ""), meta.get("source", ""),
                             Path(m.name).name])
            rec["donor"] = meta.get("donor") or parse_donor(blob) or ""
            rec["condition"] = meta.get("condition") or parse_condition(blob) or ""
            rows.append(rec)
    return rows


# --------------------------------------------------------------------------- #
def summarise(rows: list[dict], kind: str) -> dict:
    donors = sorted({r["donor"] for r in rows if r.get("donor")})
    by_donor: dict[str, set] = {}
    for r in rows:
        if r.get("donor"):
            by_donor.setdefault(r["donor"], set()).add(r.get("condition", ""))
    paired = [d for d, cs in by_donor.items()
              if "normal" in cs and (cs - {"normal"})]
    prog = [d for d, cs in by_donor.items()
            if "luad" in cs and (cs & {"aah", "ais", "mia"})]
    mt = sum(r.get("n_mt_features", 0) for r in rows)
    return {"kind": kind, "n_units": len(rows), "n_donors": len(donors),
            "donors_with_normal_and_lesion": len(paired),
            "donors_with_precursor_and_invasive": len(prog),
            "mt_features_total": mt,
            "mito_qc_available": mt > 0,
            "conditions": sorted({r.get("condition", "") for r in rows if r.get("condition")})}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# --------------------------------------------------------------------------- #
def run(args) -> int:
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []

    if args.visium:
        soft = read_soft(Path(args.soft_visium)) if args.soft_visium else {}
        rows = inventory_visium(Path(args.visium), soft)
        write_csv(out / "section_manifest.csv", rows)
        s = summarise(rows, "visium")
        summaries.append(s)
        print(f"VISIUM  {s['n_units']} sections, {s['n_donors']} donors, "
              f"{s['donors_with_precursor_and_invasive']} with precursor+invasive, "
              f"{s['donors_with_normal_and_lesion']} with normal+lesion")
        print(f"        mitochondrial QC available: {s['mito_qc_available']}")
        forks = sum(r["resource_forks_skipped"] for r in rows)
        print(f"        AppleDouble resource forks skipped: {forks}")

    if args.snrna:
        soft = read_soft(Path(args.soft_snrna)) if args.soft_snrna else {}
        rows = inventory_snrna(Path(args.snrna), soft)
        write_csv(out / "sample_manifest.csv", rows)
        s = summarise(rows, "snrna")
        summaries.append(s)
        print(f"snRNA   {s['n_units']} samples, {s['n_donors']} donors, "
              f"{s['donors_with_normal_and_lesion']} paired normal+lesion")
        print(f"        mitochondrial QC available: {s['mito_qc_available']}")
        bad = [r["sample"] for r in rows if not r["format_ok"]]
        if bad:
            print(f"        FORMAT WARNING on {len(bad)} sample(s): {bad[:5]}")

    (out / "inventory_summary.json").write_text(
        json.dumps({"targets": TARGETS, "summaries": summaries}, indent=2) + "\n")
    print(f"\n  wrote {out/'inventory_summary.json'}")
    return 0


# --------------------------------------------------------------------------- #
def _selftest() -> int:
    """Build a synthetic archive carrying both documented traps, then parse it."""
    import tempfile
    fails = []

    def check(name, cond, detail=""):
        print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
        if not cond:
            fails.append(name)

    # ---- regression: the real metadata formats of BOTH series ------------
    # These strings are verbatim from the 2026-11-23 inventory run. The
    # Visium series writes "patient 1" where snRNA writes "p3"; a parser
    # handling only the snRNA form returned 0 of 56 Visium donors while
    # reporting success, which is why they are pinned here.
    print("Donor/condition parsing -- real strings, both series")
    for text, want_d, want_c in [
        ("Lung tissue with AAH of patient 1 [ST]", "p1", "aah"),
        ("Lung tissue with LUAD of patient 1 [ST]", "p1", "luad"),
        ("Lung tissue with AIS of patient 3 [ST]", "p3", "ais"),
        ("Lung tissue with MIA of patient 12 [ST]", "p12", "mia"),
        ("Normal lung tissue of patient 4 [ST]", "p4", "normal"),
        ("GSM9226168_P1_AAH.tar.gz", "p1", "aah"),
        ("GSM9226173_P3_LUAD.tar.gz", "p3", "luad"),
        ("p25_luad1", "p25", "luad"),
        ("p3_normal", "p3", "normal"),
    ]:
        got_d, got_c = parse_donor(text), parse_condition(text)
        check(f"{text[:40]:<40s} -> {got_d}, {got_c}",
              got_d == want_d and got_c == want_c,
              "" if (got_d == want_d and got_c == want_c)
              else f"expected {want_d}, {want_c}")
    # donor ids from the two series must normalise to a common key, or the
    # 23 shared donors cannot be joined across modalities
    check("P1 and p1 normalise alike",
          parse_donor("GSM9226168_P1_AAH.tar.gz") == parse_donor("p1_aah"))
    print()

    tmp = Path(tempfile.mkdtemp())

    def gz(text: str) -> bytes:
        return gzip.compress(text.encode())

    def add(tf, name, data: bytes):
        ti = tarfile.TarInfo(name)
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))

    # --- a synthetic Visium section, with resource forks and BOTH positions files
    feats = "\n".join(
        [f"ENSG{i:05d}\tGENE{i}\tGene Expression" for i in range(40)]
        + [f"ENSGT{i}\t{t}\tGene Expression" for i, t in enumerate(TARGETS)])
    bcs = "\n".join(f"BC{i}-1" for i in range(500))
    pos = "\n".join(["barcode,in_tissue,row,col,y,x"]
                    + [f"BC{i}-1,{1 if i < 420 else 0},{i},{i},{i*2},{i*3}"
                       for i in range(500)])
    sec = io.BytesIO()
    with tarfile.open(fileobj=sec, mode="w:gz") as tf:
        add(tf, "s/filtered_feature_bc_matrix/features.tsv.gz", gz(feats))
        add(tf, "s/filtered_feature_bc_matrix/barcodes.tsv.gz", gz(bcs))
        add(tf, "s/spatial/tissue_positions.csv", pos.encode())
        add(tf, "s/spatial/tissue_positions_list.csv", pos.encode())
        add(tf, "s/spatial/scalefactors_json.json", b'{"spot_diameter_fullres":1}')
        add(tf, "s/spatial/tissue_hires_image.png", b"\x89PNG")
        add(tf, "s/spatial/._tissue_positions.csv", b"GARBAGE RESOURCE FORK")
        add(tf, "s/._spatial", b"GARBAGE")
    rec = inspect_visium_section(sec.getvalue(), "GSM_TEST")

    print("Visium section parsing")
    check("all 20 targets found", rec["targets_present"] == 20,
          f"{rec['targets_present']}/20")
    check("feature count correct", rec["n_features"] == 60, f"{rec['n_features']}")
    check("barcode count correct", rec["n_barcodes"] == 500, f"{rec['n_barcodes']}")
    check("in-tissue spots counted", rec["n_spots_in_tissue"] == 420,
          f"{rec['n_spots_in_tissue']}")
    check("resource forks skipped, not parsed", rec["resource_forks_skipped"] == 2,
          f"{rec['resource_forks_skipped']}")
    check("modern positions file preferred",
          rec["positions_file"] == "tissue_positions.csv", rec["positions_file"])
    check("no MT features on a probe panel", rec["n_mt_features"] == 0)
    check("hires image detected", rec["has_hires_image"])
    check("scalefactors detected", rec["has_scalefactors"])

    # --- the fake-mtx snRNA format
    print("\nsnRNA dense-TSV parsing (the fake-.mtx trap)")
    hdr = "\t".join(f"BC{i}" for i in range(12))
    body = "\n".join([f"{t}\t" + "\t".join("1" for _ in range(12)) for t in TARGETS]
                     + [f"GENE{i}\t" + "\t".join("0" for _ in range(12))
                        for i in range(30)])
    srec = inspect_snrna_sample(gz(hdr + "\n" + body), "GSM_SN")
    check("header parsed as barcodes", srec["n_barcodes"] == 12, f"{srec['n_barcodes']}")
    check("gene rows counted", srec["n_genes"] == 50, f"{srec['n_genes']}")
    check("all 20 targets found", srec["targets_present"] == 20)
    check("format flagged ok", srec["format_ok"])
    mm = inspect_snrna_sample(gz("%%MatrixMarket matrix coordinate integer general\n3 3 3"),
                              "GSM_MM")
    check("a REAL MatrixMarket file is flagged, not misparsed", not mm["format_ok"])

    # --- metadata parsing
    print("\nMetadata parsing")
    check("donor from title", parse_donor("p12_luad_section2") == "p12")
    check("condition longest-match", parse_condition("p3_normal1") == "normal")
    check("aah matched", parse_condition("GSM123 p7 AAH lesion") == "aah")
    check("no false positive", parse_condition("p9_unknown_tissue") is None)
    check("resource-fork detector", is_resource_fork("a/._b.csv")
          and not is_resource_fork("a/b.csv"))

    # --- summary arithmetic
    print("\nDesign summary")
    rows = ([{"donor": f"p{i}", "condition": "normal", "n_mt_features": 0} for i in range(5)]
            + [{"donor": f"p{i}", "condition": "luad", "n_mt_features": 0} for i in range(5)]
            + [{"donor": f"p{i}", "condition": "aah", "n_mt_features": 0} for i in range(3)])
    s = summarise(rows, "test")
    check("donor count", s["n_donors"] == 5, f"{s['n_donors']}")
    check("paired normal+lesion", s["donors_with_normal_and_lesion"] == 5)
    check("precursor+invasive", s["donors_with_precursor_and_invasive"] == 3)
    check("mito flagged unavailable", not s["mito_qc_available"])

    print("\n" + ("ALL TESTS PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--visium", help="GSE307534_RAW.tar")
    ap.add_argument("--snrna", help="GSE308103_RAW.tar")
    ap.add_argument("--soft-visium")
    ap.add_argument("--soft-snrna")
    ap.add_argument("--outdir", default="results/inventory")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not (a.visium or a.snrna):
        ap.error("give --visium and/or --snrna, or --selftest")
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
