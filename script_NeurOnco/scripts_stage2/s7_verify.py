#!/usr/bin/env python3
"""S7 eligibility verification for GSE308103 (snRNA) and GSE307534 (Visium).

    python -I s7_verify.py inventory --tar /data/geo/GSE308103_RAW.tar
    python -I s7_verify.py panel     --tar /data/geo/GSE308103_RAW.tar
    python -I s7_verify.py detect    --tar /data/geo/GSE308103_RAW.tar \
        --gates-passed --declared-bar 0.05

WHAT THIS TOOL CAN AND CANNOT DO
It counts features and nonzero entries. That is all. There is no
normalization, no module scoring, no differential expression, no enrichment
and no statistical test anywhere in this file, and none is to be added to it.
The eligibility gates must not become outcome-driven, so the tool that decides
eligibility is built without the ability to produce an outcome.

THE GATES, IN ORDER
  1 inventory  Does the series contain adjacent-normal / non-lesional samples,
               and do enough donors have both a lesion and a normal to pair?
               The repository for this preprint describes a progression series
               (AAH, AIS, MIA, IAC) and never mentions normal tissue, and
               "23 patients" is the snRNA-Visium overlap, not a paired-donor
               count. If there are no normals, S7 requires paired tumour and
               normal WITHIN donor, and the cohort is closed here.
  2 panel      Is GRIA1 on the probe panel at all? GSE308103 is fixed RNA
               profiling and GSE307534 is CytAssist -- both probe-based, so a
               gene is either measured or absent by construction. This is a
               membership question, not a detection-fraction question, and no
               sample size addresses a hard zero.
  3 detect     Only if 1 and 2 pass, and only with a detection bar declared in
               writing BEFORE the numbers are read. Reports the distribution
               across samples, never a pooled percentage alone, so that
               detection carried by a few samples is visible.

Gates 4-6 (remaining target genes, annotation resolution, snRNA-Visium
correspondence) follow in `claude/s7-cohort-enumeration.md` section 6 and need
the series metadata, not only the RAW archive.

SECURITY NOTE
A GEO archive is untrusted input. Keep each tar in its own directory, run this
script from a different directory, pass paths as arguments, and invoke python
with -I so the archive's directory is not placed on the import path. This
script only ever reads members from the archive; it never extracts to disk and
never executes anything from it.
"""
from __future__ import annotations

import argparse
import gzip
import io
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# FROZEN DECLARATIONS
# ---------------------------------------------------------------------------

# Genes whose panel membership decides which hypotheses this cohort can address.
# The receptor core first, then the genes the within-CD8 analysis turned on.
TARGETS = ["GRIA1", "ADRB1", "ADRB2", "PRF1", "GZMB", "GZMK",
           "IL6", "IL1B", "TNF", "CSF3", "SPP1", "GDF15", "LIF", "IL11",
           "INHBA", "TGFB1", "NGF", "ARTN", "GDNF", "NRTN"]

# GRIA1 alone decides Gate 2's verdict. The rest are reported for information,
# because one pass over a features file costs nothing extra and reporting a
# panel's contents is not an outcome. The DECISION is still sequenced: if GRIA1
# is absent, this cohort does not answer the question it was sought for,
# whatever else the panel carries.
GATE2_DECIDING_GENE = "GRIA1"

# Tokens that would indicate a non-lesional / adjacent-normal sample. Declared
# before the archive was listed so that the search is not tuned to what is
# found. Matched case-insensitively against member filenames.
NORMAL_TOKENS = ["normal", "adjacent", "nat", "non.?tumou?r", "non.?lesion",
                 "healthy", "para.?cancer", "paracancer", "ctrl", "control"]
LESION_TOKENS = ["aah", "ais", "mia", "iac", "tumou?r", "lesion", "invasive"]

# GSE308103 and GSE307534 name members GSM<id>_p<N>_<condition>.<ext>, which is
# regular enough to cross-tabulate donor against condition directly. Declared
# as a pattern rather than inferred per archive, and the cross-tab prints the
# unparsed remainder so a member this does not match cannot pass unnoticed.
SAMPLE_PAT = re.compile(r"^gsm\d+[_-](p\d+)[_-]([a-z0-9\-]+?)(?:\.|$)")
NORMAL_COND = re.compile(r"^(normal|adjacent|nat|healthy|control|ctrl)")


def members(tar: Path) -> list[str]:
    # A missing path is the likeliest operator error across three stages, and a
    # tarfile traceback does not say which argument was wrong.
    if not tar.exists():
        sys.exit(f"not found: {tar}\n"
                 f"  (resolved from the current directory: {Path.cwd()})\n"
                 "  Pass the path as it is from here — a leading ~ expands to "
                 "your home directory,\n  which is not the project directory.")
    if not tarfile.is_tarfile(tar):
        sys.exit(f"not a tar archive: {tar}")
    with tarfile.open(tar, "r:*") as tf:
        return tf.getnames()


def gsm_of(name: str) -> str:
    m = re.match(r"(GSM\d+)", Path(name).name)
    return m.group(1) if m else "(no GSM prefix)"


def read_member_text(tar: Path, name: str) -> str:
    with tarfile.open(tar, "r:*") as tf:
        f = tf.extractfile(name)
        if f is None:
            return ""
        raw = f.read()
    if name.endswith(".gz"):
        raw = gzip.decompress(raw)
    return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
def cmd_inventory(a) -> None:
    for tar in a.tar:
        names = members(tar)
        print("=" * 78)
        print(f"GATE 1 — INVENTORY: {tar.name}")
        print("=" * 78)
        print(f"  {len(names)} members")

        by_gsm = defaultdict(list)
        for n in names:
            by_gsm[gsm_of(n)].append(Path(n).name)
        print(f"  {len(by_gsm)} distinct GSM accessions\n")

        # file-type census, so the layout is visible before anything is read
        kinds = defaultdict(int)
        for n in names:
            b = Path(n).name
            for k in ("features.tsv", "genes.tsv", "barcodes.tsv", "matrix.mtx",
                      "filtered_feature_bc_matrix.h5", "raw_feature_bc_matrix.h5",
                      "spatial", "tissue_positions", "scalefactors",
                      "molecule_info", ".csv", ".h5ad", ".rds"):
                if k in b:
                    kinds[k] += 1
                    break
            else:
                kinds["(other)"] += 1
        print("  file types present:")
        for k, v in sorted(kinds.items(), key=lambda x: -x[1]):
            print(f"    {k:34s} {v}")

        # ---- the design question -----------------------------------------
        # Filenames in a GEO RAW archive usually carry the submitter's sample
        # name. That is suggestive, NOT authoritative: the series SOFT file is
        # the authority for sample titles and characteristics, and the command
        # for it is printed below.
        print("\n  sample-name tokens (filenames, lowercased, GSM prefix "
              "stripped):")
        toks = sorted({re.sub(r"^GSM\d+[_-]?", "", b).lower()
                       for bs in by_gsm.values() for b in bs})
        shown = [t for t in toks if not re.match(
            r"^(features|genes|barcodes|matrix)\.", t)]
        for t in shown[:40]:
            print(f"    {t}")
        if len(shown) > 40:
            print(f"    … and {len(shown) - 40} more")

        # ---- donor x condition cross-tab: this is what Gate 1 asks for ----
        tab = defaultdict(set)
        unparsed = []
        for n in names:
            m = SAMPLE_PAT.match(Path(n).name.lower())
            if m:
                tab[m.group(1)].add(m.group(2))
            else:
                unparsed.append(Path(n).name)
        if tab:
            conds = sorted({c for cs in tab.values() for c in cs})
            print(f"\n  donor x condition ({len(tab)} donors, "
                  f"{len(conds)} conditions):")
            print("    donor  " + "".join(f"{c[:9]:>10s}" for c in conds))
            def dkey(d):
                return int(re.sub(r"\D", "", d) or 0)
            paired = 0
            for d in sorted(tab, key=dkey):
                cs = tab[d]
                has_n = any(NORMAL_COND.match(c) for c in cs)
                has_l = any(not NORMAL_COND.match(c) for c in cs)
                paired += bool(has_n and has_l)
                row = "".join(f"{'  x' if c in cs else '   ':>10s}"
                              for c in conds)
                print(f"    {d:6s}" + row
                      + ("   PAIRED" if has_n and has_l else ""))
            print(f"\n  donors with BOTH a non-lesional and a lesion sample: "
                  f"**{paired}** of {len(tab)}")
            if unparsed:
                print(f"  members not matching the naming pattern: "
                      f"{len(unparsed)}")
                for u in unparsed[:5]:
                    print(f"    {u}")

        joined = " ".join(Path(n).name.lower() for n in names)
        hits_n = [t for t in NORMAL_TOKENS if re.search(t, joined)]
        hits_l = [t for t in LESION_TOKENS if re.search(t, joined)]
        print(f"\n  normal-tissue tokens matched : "
              f"{', '.join(hits_n) if hits_n else 'NONE'}")
        print(f"  lesion tokens matched        : "
              f"{', '.join(hits_l) if hits_l else 'none'}")
        if hits_n:
            print("\n  -> filenames suggest non-lesional samples MAY be "
                  "present. Confirm against the\n     series metadata before "
                  "treating Gate 1 as passed, and count donors having BOTH a\n"
                  "     lesion and a normal — S7 requires pairing within "
                  "donor, not merely the\n     presence of normals somewhere "
                  "in the series.")
        else:
            print("\n  -> NO normal-tissue token appears in any filename. This "
                  "is consistent with the\n     repository's description of a "
                  "lesion-progression series that never mentions\n     normal "
                  "tissue. If the series metadata confirms it, GATE 1 FAILS "
                  "and the cohort\n     is closed for S7, which requires "
                  "paired tumour and normal within donor.")

    print(f"\n{'=' * 78}")
    print("AUTHORITATIVE CHECK — filenames are suggestive, metadata decides:")
    print("=" * 78)
    for acc in ("GSE308103", "GSE307534"):
        pre = acc[:-3] + "nnn"
        print(f'  curl -s "https://ftp.ncbi.nlm.nih.gov/geo/series/{pre}/'
              f'{acc}/soft/{acc}_family.soft.gz" \\')
        print('    | gunzip | grep -E "^\\!Sample_(title|source_name_ch1|'
              'characteristics_ch1)"')
    print("\n  Read the sample titles and characteristics. Gate 1 passes only "
          "if enough donors\n  have BOTH a lesion and a non-lesional sample. "
          "Then run: s7_verify.py panel")


# ---------------------------------------------------------------------------
def features_from_member(tar: Path, name: str) -> list[tuple[str, str, str]]:
    """Return (id, symbol, type) rows from a features/genes tsv member."""
    txt = read_member_text(tar, name)
    out = []
    for line in txt.splitlines():
        if not line.strip():
            continue
        p = line.split("\t")
        out.append((p[0], p[1] if len(p) > 1 else p[0],
                    p[2] if len(p) > 2 else ""))
    return out


def features_from_h5(tar: Path, name: str) -> list[tuple[str, str, str]]:
    try:
        import h5py
    except ImportError:
        return []
    with tarfile.open(tar, "r:*") as tf:
        f = tf.extractfile(name)
        if f is None:
            return []
        buf = io.BytesIO(f.read())
    out = []
    with h5py.File(buf, "r") as h:
        grp = h["matrix/features"] if "matrix" in h else None
        if grp is None:
            return []
        ids = [x.decode() for x in grp["id"][:]]
        names_ = [x.decode() for x in grp["name"][:]]
        types = ([x.decode() for x in grp["feature_type"][:]]
                 if "feature_type" in grp else [""] * len(ids))
        out = list(zip(ids, names_, types))
    return out


def dense_stream(tar: Path, name: str):
    """Yield decoded lines of a gzipped text member without loading it whole."""
    with tarfile.open(tar, "r:*") as tf:
        f = tf.extractfile(name)
        if f is None:
            return
        stream = gzip.GzipFile(fileobj=f) if name.endswith(".gz") else f
        for raw in stream:
            yield raw.decode("utf-8", errors="replace")


def dense_genes(tar: Path, name: str):
    """Gene symbols from column 1 of a dense gene x barcode TSV.

    GSE308103's members are named `*.raw_counts.mtx.txt.gz` but are NOT
    MatrixMarket: line 1 is the barcode header and each later line is
    `SYMBOL<TAB>count<TAB>…`. So the feature list lives in column 1 and there
    is no companion features.tsv to read. Only field 0 is split, so the row is
    never materialised.
    """
    syms, ncells, nrows = [], 0, 0
    for i, line in enumerate(dense_stream(tar, name)):
        if i == 0:
            ncells = len(line.rstrip("\n").split("\t"))
            continue
        if not line.strip():
            continue
        syms.append(line.split("\t", 1)[0].strip().upper())
        nrows += 1
    return syms, ncells, nrows


def dense_detect(tar: Path, name: str, targets: set[str]):
    """Nonzero counts for target rows of a dense TSV. Counts only."""
    found, ncells = {}, 0
    for i, line in enumerate(dense_stream(tar, name)):
        if i == 0:
            ncells = len(line.rstrip("\n").split("\t"))
            continue
        if not line.strip():
            continue
        sym, sep, rest = line.partition("\t")
        sym = sym.strip().upper()
        if sym not in targets:
            continue
        vals = rest.rstrip("\n").split("\t")
        found[sym] = sum(1 for v in vals if v not in ("0", "", "0.0"))
    return found, ncells


class _Stop(Exception):
    """Raised by a handler to end a streaming walk early."""


def walk_nested(tar: Path, member: str, handlers: dict) -> None:
    """Stream a nested .tar.gz member, invoking handlers in archive order.

    GSE307534 stores each Visium sample as a ~106 MB nested `.tar.gz`. A
    non-seeking reader ("r|gz") is the only way to read one without holding it
    in memory, and it yields members strictly in order:

        filtered_feature_bc_matrix/features.tsv.gz   (~156 KB)
        filtered_feature_bc_matrix/barcodes.tsv.gz
        filtered_feature_bc_matrix/matrix.mtx.gz     (~69 MB)
        spatial/…

    so features are reached before the matrix and one pass serves both. Each
    handler must consume its file object immediately: with a streaming reader
    the object is invalid once iteration advances. A handler raising _Stop ends
    the walk, which is what makes panel membership cheap — it stops ~156 KB
    into a 106 MB file.
    """
    with tarfile.open(tar, "r:*") as outer:
        src = outer.extractfile(member)
        if src is None:
            return
        with tarfile.open(fileobj=src, mode="r|gz") as inner:
            try:
                for m in inner:
                    if not m.isfile() or Path(m.name).name.startswith("._"):
                        continue          # skip macOS resource forks
                    for pat, fn in handlers.items():
                        if re.search(pat, m.name):
                            f = inner.extractfile(m)
                            if f is not None:
                                fn(m.name, f)
                            break
            except _Stop:
                pass


def read_tsv_gz_stream(f) -> list[list[str]]:
    return [ln.decode("utf-8", "replace").rstrip("\n").split("\t")
            for ln in gzip.GzipFile(fileobj=f) if ln.strip()]


def count_mtx_stream(f, rows_wanted: set[int]):
    """Nonzero entries per wanted row of a gzipped MatrixMarket stream."""
    counts: dict[int, int] = defaultdict(int)
    ncols, seen_dims = 0, False
    for raw in gzip.GzipFile(fileobj=f):
        line = raw.decode("ascii", "replace")
        if line.startswith("%"):
            continue
        p = line.split()
        if len(p) < 3:
            continue
        if not seen_dims:
            ncols = int(p[1])
            seen_dims = True
            continue
        r = int(p[0])
        if r in rows_wanted:
            counts[r] += 1
    return counts, ncols


def find_nested_members(names: list[str]) -> list[str]:
    return [n for n in names if Path(n).name.endswith((".tar.gz", ".tgz"))]


def find_dense_members(names: list[str]) -> list[str]:
    return [n for n in names
            if re.search(r"raw_counts\.mtx\.txt(\.gz)?$", Path(n).name)]


def find_feature_members(names: list[str]) -> list[str]:
    hits = [n for n in names
            if re.search(r"(features|genes)\.tsv(\.gz)?$", Path(n).name)]
    if hits:
        return hits
    return [n for n in names if Path(n).name.endswith(".h5")]


def cmd_panel(a) -> None:
    any_missing_deciding = False
    for tar in a.tar:
        names = members(tar)
        print("=" * 78)
        print(f"GATE 2 — PANEL / FEATURE MEMBERSHIP: {tar.name}")
        print("=" * 78)

        nested = find_nested_members(names)
        if nested:
            print(f"  nested per-sample archives: {len(nested)}; reading up "
                  f"to {a.max_samples}\n  (streaming stops at features.tsv.gz "
                  "— ~156 KB into each ~106 MB member)")
            per = {}
            for n in nested[:a.max_samples]:
                box = {}

                def grab(_nm, f, box=box):
                    rows = read_tsv_gz_stream(f)
                    box["syms"] = {r[1].upper() for r in rows if len(r) > 1}
                    box["n"] = len(rows)
                    raise _Stop

                walk_nested(tar, n, {r"features\.tsv\.gz$": grab})
                if "syms" not in box:
                    print(f"    {Path(n).name}: no features.tsv.gz found")
                    continue
                per[Path(n).name] = (box["syms"], box["n"])
                print(f"    {Path(n).name[:52]:52s} {box['n']:>7,} features")
            if not per:
                print("  no readable feature table in any nested archive.")
                continue
            rowcounts = {v[1] for v in per.values()}
            print(f"\n  feature counts across samples: {sorted(rowcounts)}  "
                  f"{'(consistent)' if len(rowcounts) == 1 else '(INCONSISTENT)'}")
            sets = [v[0] for v in per.values()]
            print(f"\n  {'gene':10s} {'present':>9s}   in")
            for g in a.gene:
                k = sum(1 for s in sets if g.upper() in s)
                verdict = ("YES" if k == len(sets)
                           else "NO" if k == 0 else "PARTIAL")
                print(f"  {g:10s} {verdict:>9s}   {k}/{len(sets)} samples")
                if g.upper() == GATE2_DECIDING_GENE and k != len(sets):
                    any_missing_deciding = True
            continue

        dense = find_dense_members(names)
        if dense:
            print(f"  dense gene x barcode TSV layout: {len(dense)} members; "
                  f"reading up to {a.max_samples}")
            per = {}
            for n in dense[:a.max_samples]:
                syms, ncells, nrows = dense_genes(tar, n)
                per[Path(n).name] = (set(syms), ncells, nrows)
                print(f"    {Path(n).name[:52]:52s} {nrows:>7,} genes  "
                      f"{ncells:>6,} barcodes")
            rowcounts = {v[2] for v in per.values()}
            print(f"\n  gene-row counts across samples: {sorted(rowcounts)}  "
                  f"{'(consistent)' if len(rowcounts) == 1 else '(INCONSISTENT)'}")
            n_any = max(rowcounts)
            print("  -> a full Cell Ranger human reference is ~36,000 rows; a "
                  "10x Flex probe set is\n     ~18,000. "
                  + ("This looks like a FULL TRANSCRIPTOME reference, so the "
                     "probe-panel\n     concern in s7-cohort-enumeration.md "
                     "section 2b does NOT apply to this series."
                     if n_any > 25000 else
                     "This is consistent with a PROBE PANEL, so panel "
                     "membership is decisive\n     and section 2b applies."))
            sets = [v[0] for v in per.values()]
            print(f"\n  {'gene':10s} {'present':>9s}   in")
            for g in a.gene:
                k = sum(1 for s in sets if g.upper() in s)
                verdict = ("YES" if k == len(sets)
                           else "NO" if k == 0 else "PARTIAL")
                print(f"  {g:10s} {verdict:>9s}   {k}/{len(sets)} samples")
                if g.upper() == GATE2_DECIDING_GENE and k != len(sets):
                    any_missing_deciding = True
            continue

        feats = find_feature_members(names)
        if not feats:
            print("  no features/genes tsv and no .h5 member found — cannot "
                  "establish panel\n  contents from this archive. Inspect the "
                  "member list from `inventory`.")
            continue
        print(f"  {len(feats)} feature-table members; reading up to "
              f"{a.max_samples}")

        per_sample = {}
        for n in feats[:a.max_samples]:
            rows = (features_from_h5(tar, n) if n.endswith(".h5")
                    else features_from_member(tar, n))
            if not rows:
                print(f"    {Path(n).name}: unreadable or empty "
                      "(h5py missing?)")
                continue
            syms = {r[1].upper() for r in rows}
            per_sample[Path(n).name] = (len(rows), syms)

        if not per_sample:
            print("  no readable feature table.")
            continue

        sizes = {v[0] for v in per_sample.values()}
        print(f"  feature counts across samples: "
              f"{sorted(sizes)}  "
              f"{'(consistent)' if len(sizes) == 1 else '(INCONSISTENT)'}")

        # consensus: a gene counts as on-panel only if present in every
        # feature table read, so an inconsistent panel cannot pass silently
        all_syms = [v[1] for v in per_sample.values()]
        print(f"\n  {'gene':10s} {'on panel':>10s}   present in")
        for g in a.gene:
            n_in = sum(1 for s in all_syms if g.upper() in s)
            verdict = ("YES" if n_in == len(all_syms)
                       else "NO" if n_in == 0 else "PARTIAL")
            print(f"  {g:10s} {verdict:>10s}   {n_in}/{len(all_syms)} tables")
            if g.upper() == GATE2_DECIDING_GENE and n_in != len(all_syms):
                any_missing_deciding = True

        # probe panels can carry several probes per gene; report the count for
        # the deciding gene so a single-probe gene is not mistaken for absence
        first = next(iter(per_sample))
        rows = (features_from_h5(tar, feats[0]) if feats[0].endswith(".h5")
                else features_from_member(tar, feats[0]))
        nprobe = sum(1 for r in rows
                     if r[1].upper() == GATE2_DECIDING_GENE)
        print(f"\n  probes matching {GATE2_DECIDING_GENE} in {first}: {nprobe}")

    print(f"\n{'=' * 78}")
    if any_missing_deciding:
        print(f"GATE 2 FAILS — {GATE2_DECIDING_GENE} is not on the panel in "
              "every feature table.")
        print("A probe-based assay does not measure what the panel omits, and "
              "no sample size\naddresses that. This cohort does not answer the "
              f"{GATE2_DECIDING_GENE} question.\nRecord it as not addressable "
              "and do NOT proceed to `detect` for that gene.")
    else:
        print(f"GATE 2 passes for {GATE2_DECIDING_GENE}.")
        print("Before running `detect`: fix the detection bar IN WRITING. The "
              "27.7% from LuCA is\nthe reason for the test, not a threshold. "
              "A bar chosen after the numbers are read\nis worthless, and "
              "`detect` requires --declared-bar precisely so that the choice "
              "is\nrecorded in the command that produced the output.")


# ---------------------------------------------------------------------------
def nonzero_counts_mtx(tar: Path, mtx: str, rows_wanted: set[int]):
    """Count nonzero entries per wanted row, streaming the MTX coordinates.

    Matrix Market coordinate format: header, then `nrows ncols nnz`, then
    `row col value` one per line, 1-based. Streaming avoids densifying and
    avoids loading the matrix; only the wanted rows are tallied.
    """
    counts = defaultdict(int)
    ncols = 0
    with tarfile.open(tar, "r:*") as tf:
        f = tf.extractfile(mtx)
        if f is None:
            return counts, 0
        stream = gzip.GzipFile(fileobj=f) if mtx.endswith(".gz") else f
        seen_dims = False
        for raw in stream:
            line = raw.decode("ascii", errors="replace")
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            if not seen_dims:
                ncols = int(parts[1])
                seen_dims = True
                continue
            r = int(parts[0])
            if r in rows_wanted:
                counts[r] += 1
    return counts, ncols


def cmd_detect(a) -> None:
    if not a.gates_passed:
        sys.exit("refusing to run: pass --gates-passed only after Gates 1 and "
                 "2 have passed\nand been recorded. Detection statistics on a "
                 "cohort that fails the design or\npanel gate are not "
                 "informative and invite an outcome-driven decision.")
    print("=" * 78)
    print("GATE 3 — DETECTION DISTRIBUTION")
    print("=" * 78)
    print(f"  declared bar: {a.declared_bar:.3f} fraction of "
          "nuclei/spots nonzero")
    print("  recorded in this command line, fixed before the numbers below "
          "were read.")
    print("  Reported PER SAMPLE as well as pooled, so detection carried by a "
          "few samples\n  is visible rather than averaged away.\n")

    for tar in a.tar:
        names = members(tar)

        nested = find_nested_members(names)
        if nested:
            targets = {g.upper() for g in a.gene}
            print(f"  {tar.name}: nested archives, {len(nested)} samples; "
                  f"reading up to {a.max_samples}")
            print("  (each pass streams a ~69 MB matrix.mtx.gz — expect "
                  "tens of seconds per sample)")
            rows = []
            for n in nested[:a.max_samples]:
                box = {}

                def on_feat(_nm, f, box=box):
                    fr = read_tsv_gz_stream(f)
                    # MatrixMarket rows are 1-based and follow features order
                    box["idx"] = {i + 1: r[1].upper()
                                  for i, r in enumerate(fr)
                                  if len(r) > 1 and r[1].upper() in targets}
                    box["nfeat"] = len(fr)

                def on_mtx(_nm, f, box=box):
                    if not box.get("idx"):
                        raise _Stop
                    box["counts"], box["ncols"] = count_mtx_stream(
                        f, set(box["idx"]))
                    raise _Stop

                walk_nested(tar, n, {r"features\.tsv\.gz$": on_feat,
                                     r"matrix\.mtx\.gz$": on_mtx})
                lab = re.sub(r"^GSM\d+_", "", Path(n).name)
                lab = re.sub(r"\.tar\.gz$", "", lab)
                if "counts" not in box:
                    print(f"    {lab}: no matrix read "
                          f"({'no target features' if not box.get('idx') else 'stream failed'})")
                    continue
                agg = defaultdict(int)
                for r, c in box["counts"].items():
                    agg[box["idx"][r]] += c
                present = set(box["idx"].values())
                for g in a.gene:
                    if g.upper() not in present:
                        rows.append((lab, g, -1, box["ncols"], float("nan")))
                        continue
                    nz = agg.get(g.upper(), 0)
                    rows.append((lab, g, nz, box["ncols"],
                                 nz / box["ncols"] if box["ncols"] else 0.0))
            if not rows:
                print("    nothing evaluable.")
                continue
            print(f"\n    {'sample':24s} {'gene':8s} {'nonzero':>9s} "
                  f"{'spots':>9s} {'frac':>8s}  bar")
            for s, g, nz, nc, fr in rows:
                if nz < 0:
                    print(f"    {s[:24]:24s} {g:8s} {'absent':>9s} "
                          f"{nc:>9d} {'—':>8s}  NOT ON PANEL")
                    continue
                print(f"    {s[:24]:24s} {g:8s} {nz:>9d} {nc:>9d} "
                      f"{fr:>8.4f}  "
                      f"{'pass' if fr >= a.declared_bar else 'BELOW'}")
            print("\n    per-gene summary across samples:")
            for g in a.gene:
                fr = [r[4] for r in rows if r[1] == g and r[2] >= 0]
                if not fr:
                    continue
                fr_s = sorted(fr)
                npass = sum(1 for x in fr if x >= a.declared_bar)
                print(f"      {g:8s} median {fr_s[len(fr_s)//2]:.4f}  "
                      f"min {min(fr):.4f}  max {max(fr):.4f}  "
                      f"{npass}/{len(fr)} samples at or above the bar")
            print("\n    NOTE: a Visium spot pools roughly 1-10 cells of whole-"
                  "tissue RNA. These\n    fractions are therefore NOT "
                  "comparable to the per-nucleus fractions from\n    "
                  "GSE308103, and the 5% bar was declared for nuclei. A "
                  "spot-level bar is a\n    separate declaration and has not "
                  "been made.")
            continue

        dense = find_dense_members(names)
        if dense:
            targets = {g.upper() for g in a.gene}
            print(f"  {tar.name}: dense TSV layout, {len(dense)} samples; "
                  f"reading up to {a.max_samples}")
            rows = []
            for n in dense[:a.max_samples]:
                found, ncells = dense_detect(tar, n, targets)
                lab = re.sub(r"^GSM\d+_", "", Path(n).name)
                lab = re.sub(r"\.raw_counts.*$", "", lab)
                for g in a.gene:
                    nz = found.get(g.upper())
                    if nz is None:
                        rows.append((lab, g, -1, ncells, float("nan")))
                    else:
                        rows.append((lab, g, nz, ncells,
                                     nz / ncells if ncells else 0.0))
            if not rows:
                print("    nothing evaluable.")
                continue
            print(f"\n    {'sample':24s} {'gene':8s} {'nonzero':>9s} "
                  f"{'barcodes':>9s} {'frac':>8s}  bar")
            for s, g, nz, nc, fr in rows:
                if nz < 0:
                    print(f"    {s[:24]:24s} {g:8s} {'absent':>9s} "
                          f"{nc:>9d} {'—':>8s}  NOT ON PANEL")
                    continue
                print(f"    {s[:24]:24s} {g:8s} {nz:>9d} {nc:>9d} "
                      f"{fr:>8.4f}  "
                      f"{'pass' if fr >= a.declared_bar else 'BELOW'}")
            print("\n    per-gene summary across samples:")
            for g in a.gene:
                fr = [r[4] for r in rows if r[1] == g and r[2] >= 0]
                if not fr:
                    continue
                fr_s = sorted(fr)
                npass = sum(1 for x in fr if x >= a.declared_bar)
                print(f"      {g:8s} median {fr_s[len(fr_s)//2]:.4f}  "
                      f"min {min(fr):.4f}  max {max(fr):.4f}  "
                      f"{npass}/{len(fr)} samples at or above the bar")
            print("\n    A gene clearing the bar in only a minority of "
                  "samples is not reproducibly\n    detected, whatever its "
                  "pooled fraction. That judgement is yours; this tool\n    "
                  "reports the distribution and does not aggregate it into a "
                  "verdict.")
            continue

        mtxs = [n for n in names
                if re.search(r"matrix\.mtx(\.gz)?$", Path(n).name)]
        if not mtxs:
            print(f"  {tar.name}: no matrix.mtx member. If the archive carries "
                  ".h5 matrices,\n  detection must be read from those; this "
                  "stage handles MTX triplets only.")
            continue
        print(f"  {tar.name}: {len(mtxs)} MTX members")

        rows = []
        for mtx in mtxs[:a.max_samples]:
            stem = re.sub(r"matrix\.mtx(\.gz)?$", "", mtx)
            feat = next((n for n in names
                         if n.startswith(stem)
                         and re.search(r"(features|genes)\.tsv(\.gz)?$", n)),
                        None)
            if feat is None:
                print(f"    {Path(mtx).name}: no matching features table; "
                      "skipped")
                continue
            fr = features_from_member(tar, feat)
            idx = {i + 1: r[1].upper() for i, r in enumerate(fr)
                   if r[1].upper() in {g.upper() for g in a.gene}}
            if not idx:
                print(f"    {Path(mtx).name}: none of the target genes in its "
                      "features table")
                continue
            counts, ncols = nonzero_counts_mtx(tar, mtx, set(idx))
            agg = defaultdict(int)
            for r, c in counts.items():
                agg[idx[r]] += c
            for g in a.gene:
                n = agg.get(g.upper(), 0)
                frac = n / ncols if ncols else 0.0
                rows.append((Path(mtx).name, g, n, ncols, frac))

        if not rows:
            print("    nothing evaluable.")
            continue
        print(f"\n    {'sample':44s} {'gene':8s} {'nonzero':>9s} "
              f"{'barcodes':>9s} {'frac':>8s}  bar")
        for s, g, n, nc, fr in rows:
            mark = "pass" if fr >= a.declared_bar else "BELOW"
            print(f"    {s[:44]:44s} {g:8s} {n:>9d} {nc:>9d} {fr:>8.4f}  "
                  f"{mark}")

        print("\n    per-gene summary across samples:")
        for g in a.gene:
            fr = [r[4] for r in rows if r[1] == g]
            if not fr:
                continue
            npass = sum(1 for x in fr if x >= a.declared_bar)
            fr_s = sorted(fr)
            med = fr_s[len(fr_s) // 2]
            print(f"      {g:8s} median {med:.4f}  min {min(fr):.4f}  "
                  f"max {max(fr):.4f}  {npass}/{len(fr)} samples at or above "
                  "the bar")
        print("\n    A gene clearing the bar in only a minority of samples is "
              "not reproducibly\n    detected, whatever its pooled fraction. "
              "That judgement is yours; this tool\n    reports the "
              "distribution and does not aggregate it into a verdict.")


def cmd_peek(a) -> None:
    """Show what a member actually is, rather than guessing from its name.

    GSE308103 members are `*.raw_counts.mtx.txt.gz` with no companion features
    or barcodes file, and GSE307534 members are per-sample nested `.tar.gz`.
    Neither matches the 10x triplet layout the later stages assume, so the
    format has to be read before any stage is written against it.
    """
    for tar in a.tar:
        names = members(tar)
        sel = [n for n in names if a.match.lower() in Path(n).name.lower()]
        if not sel:
            print(f"{tar.name}: no member matching '{a.match}'. First few:")
            for n in names[:5]:
                print(f"  {Path(n).name}")
            continue
        n = sel[0]
        print("=" * 78)
        print(f"PEEK: {tar.name} :: {Path(n).name}")
        print(f"      ({len(sel)} members matched; showing the first)")
        print("=" * 78)
        with tarfile.open(tar, "r:*") as tf:
            mem = tf.getmember(n)
            print(f"  size on disk: {mem.size:,} bytes")
            f = tf.extractfile(n)
            if f is None:
                print("  not a regular file")
                continue
            blob = f.read(a.bytes)
        # a nested tar.gz: list its contents instead of printing bytes
        if Path(n).name.endswith(".tar.gz") or Path(n).name.endswith(".tar"):
            # A nested member can be ~100 MB, so a bounded prefix cannot be
            # opened as an archive. Stream it instead: "r|gz" is a
            # non-seeking reader, so members come out as they are reached and
            # the iteration stops after enough of them without reading the
            # rest of the file.
            print("  nested archive — inner members (streamed):")
            try:
                with tarfile.open(tar, "r:*") as tf2:
                    src = tf2.extractfile(n)
                    with tarfile.open(fileobj=src, mode="r|gz") as inner:
                        for i, m in enumerate(inner):
                            if i >= 40:
                                print("    … (stopped at 40)")
                                break
                            print(f"    {m.name}"
                                  + (f"   [{m.size:,} B]" if m.isfile() else ""))
            except Exception as exc:
                print(f"    could not stream: {exc}")
            continue
        if Path(n).name.endswith(".gz"):
            try:
                blob = gzip.decompress(blob)
            except Exception:
                # a truncated read cannot be fully decompressed; stream instead
                with tarfile.open(tar, "r:*") as tf:
                    g = gzip.GzipFile(fileobj=tf.extractfile(n))
                    blob = g.read(a.bytes)
        text = blob.decode("utf-8", errors="replace")
        lines = text.splitlines()
        print(f"  first {min(a.lines, len(lines))} lines:")
        for ln in lines[:a.lines]:
            print(f"    {ln[:200]}")
        if lines:
            w = [len(ln.split("\t")) for ln in lines[:50]]
            print(f"\n  tab-separated field counts in the first "
                  f"{len(w)} lines: {sorted(set(w))}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("inventory", "panel", "detect", "peek"):
        p = sub.add_parser(name)
        p.add_argument("--tar", type=Path, action="append", required=True)
        if name == "peek":
            p.add_argument("--match", required=True,
                           help="substring of the member name to inspect")
            p.add_argument("--lines", type=int, default=12)
            p.add_argument("--bytes", type=int, default=2_000_000)
            continue
        p.add_argument("--max-samples", type=int, default=8,
                       help="feature tables / matrices to read (default 8); "
                            "panel membership is a property of the assay, so "
                            "a few samples settle it")
        if name != "inventory":
            p.add_argument("--gene", action="append", default=None)
        if name == "detect":
            p.add_argument("--gates-passed", action="store_true")
            p.add_argument("--declared-bar", type=float, required=True)

    a = ap.parse_args()
    if getattr(a, "gene", None) is None and a.cmd != "inventory":
        a.gene = list(TARGETS)
    {"inventory": cmd_inventory, "panel": cmd_panel, "detect": cmd_detect,
     "peek": cmd_peek}[a.cmd](a)


if __name__ == "__main__":
    main()
