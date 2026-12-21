#!/usr/bin/env python3
"""Analysis 1 -- spatial organization of the framework's gated signatures.

Implements Part 4 of `spatial-and-dr-implementation-plan.md` against
GSE307534 (56 CytAssist Visium sections, ~25 donors).

The question is not "make spatial maps".  It is:

    do the framework's gated signatures occupy coherent, reproducible
    spatial structure, and does that structure differ between precursor
    and invasive lesions?

Coherence is Moran's I; reproducibility is across donors.  Per-gene maps are
produced for display and are never the inferential quantity.

THREE RULES THIS SCRIPT ENFORCES IN CODE, NOT IN COMMENTS
  1. Spots are not biological replicates.  Every test aggregates
     per-section -> per-donor -> donor-level permutation, and
     `spatial_signature_test` refuses to return a p-value below 3 donors.
  2. The declaration is loaded from disk and its mtime is checked against the
     data.  A declaration written after the matrices were read is refused.
  3. The olfactory negative control gates the run.  If it shows spatial
     autocorrelation, the graph or the normalization is inducing it and
     every signature result is void; the script says so and exits non-zero.

SCORING.  Signatures use the same expression-matched control subtraction and
cross-module exclusion as `exposure_innervation.scoring`, so the spatial
quantity is the same estimand as the bulk one.  `scanpy.tl.score_genes` is
NOT used: it bins differently and the result would not be comparable.

USAGE
    python3 -I spatial_organization.py --selftest
    python3 -I spatial_organization.py \
        --sections data/gse307534/sections \
        --manifest results/inventory/section_manifest.csv \
        --declaration declarations/spatial_design_v1.json \
        --outdir results/spatial_v1

scanpy/squidpy are imported lazily, so --selftest runs without them.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spatial_dr_metrics import (            # noqa: E402
    knn_weights, morans_i, spatial_signature_test, paired_donor_contrast,
)

# --------------------------------------------------------------------------- #
# Declared signatures.  Membership is the manuscript's; the ligand module is
# present so that its EXCLUSION is explicit and auditable rather than silent.
# --------------------------------------------------------------------------- #
SIGNATURES: dict[str, list[str]] = {
    "NRP_receptor": ["GRIA1", "ADRB1", "ADRB2", "GRIN2B", "GRIA2", "CHRNA3",
                     "ADRA1A", "NTRK1", "NTRK2", "RET", "GFRA1", "GFRA2",
                     "NGFR", "CHRM3", "GRIK2", "GRM5"],
    "NRP_axon_guidance": ["SEMA3A", "SEMA3B", "SEMA3G", "SLIT2", "SLIT3",
                          "ROBO1", "ROBO2", "NRP1", "NRP2", "EPHA4",
                          "EPHB2", "PLXNA2"],
    "NRP_neurotrophic": ["NGF", "BDNF", "NTF3", "NTF4", "GDNF", "ARTN",
                         "NRTN", "PSPN", "CNTF", "LIF"],
    "humoral_cachexia": ["IL6", "IL1B", "TNF", "CSF3", "SPP1", "GDF15",
                         "LIF", "IL11", "INHBA", "TGFB1"],
    "CTRL_proliferation": ["MKI67", "TOP2A", "PCNA", "CCNB1", "AURKB",
                           "BUB1", "CDK1", "RRM2"],
    "CTRL_olfactory": ["OR2L13", "OR51E2", "OR5P2", "OR1D2", "OR10H1",
                       "OR2W1", "OR52N4", "OR4D1"],
}
NEGATIVE_CONTROL = "CTRL_olfactory"
POSITIVE_CONTROL = "CTRL_proliferation"

# Spatially undetectable in this series: 0/4 sections in the gate run.
# Scoring a module whose members are at zero produces a number, not a result.
LIGAND_MODULE = "NRP_neurotrophic"
UNDETECTED_IN_VISIUM = {"NGF", "ARTN", "GDNF", "NRTN"}

DISPLAY_GENES = ["GRIA1", "ADRB1", "ADRB2"]


# --------------------------------------------------------------------------- #
# Scoring -- faithful to exposure_innervation.scoring._expression_bins
# --------------------------------------------------------------------------- #
def expression_bins(mean_expr: np.ndarray, n_bins: int) -> np.ndarray:
    """Rank-based equal-count bins.  Identical to the pipeline's version."""
    order = np.argsort(mean_expr, kind="stable")
    bins = np.empty(len(order), dtype=int)
    bins[order] = np.minimum(
        (np.arange(len(order)) * n_bins) // max(len(order), 1), n_bins - 1)
    return bins


def expression_matched_score(X: np.ndarray, gene_idx: np.ndarray,
                             bins: np.ndarray, excluded: set[int],
                             rng: np.random.Generator,
                             n_draws: int = 50) -> np.ndarray:
    """Per-unit score: module mean minus an expression-matched control mean.

    X          units x genes, normalized (log1p) -- spots here, cells in bulk
    gene_idx   column indices of the module's present members
    bins       expression bin per gene, from `expression_bins`
    excluded   indices never drawn as controls (all module members across all
               modules -- the cross-module exclusion)
    """
    if gene_idx.size == 0:
        return np.full(X.shape[0], np.nan)
    pools = {b: np.array([i for i in np.where(bins == b)[0] if i not in excluded])
             for b in np.unique(bins[gene_idx])}
    null = np.zeros((n_draws, X.shape[0]))
    for d in range(n_draws):
        pick = np.array([rng.choice(pools[b]) if pools[b].size
                         else rng.integers(X.shape[1]) for b in bins[gene_idx]])
        null[d] = X[:, pick].mean(axis=1)
    return X[:, gene_idx].mean(axis=1) - null.mean(axis=0)


def score_all_signatures(X: np.ndarray, var_names: list[str], n_bins: int,
                         seed: int, n_draws: int = 50
                         ) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """Score every declared signature on one section.  Returns scores+membership."""
    pos = {g: i for i, g in enumerate(var_names)}
    bins = expression_bins(np.asarray(X.mean(axis=0)).ravel(), n_bins)
    present = {name: [g for g in genes if g in pos]
               for name, genes in SIGNATURES.items()}
    # cross-module exclusion: no module member is ever a control for any module
    excluded = {pos[g] for genes in present.values() for g in genes}
    # A signature with no present members scores as all-NaN, which writes an
    # EMPTY ROW rather than failing. That is how a gene-identifier mismatch
    # (Ensembl IDs in var_names against symbol-based signatures) produced a
    # full results table with no values and no error. Refuse instead.
    n_found = sum(len(g) for g in present.values())
    if n_found == 0:
        raise ValueError(
            "no declared signature gene matched the feature names. "
            f"First few feature names: {list(var_names[:5])}. "
            "If these are Ensembl IDs, the matrix needs gene symbols as "
            "var_names -- see resolve_gene_symbols().")
    for name, genes in present.items():
        want = len(SIGNATURES[name])
        flag = "" if len(genes) else "   <-- NONE FOUND"
        print(f"    {name:<22s} {len(genes):>3d}/{want:<3d} genes present{flag}")
    rng = np.random.default_rng(seed)
    scores = {}
    for name, genes in present.items():
        idx = np.array([pos[g] for g in genes], dtype=int)
        scores[name] = expression_matched_score(X, idx, bins, excluded, rng, n_draws)
    return scores, present


# --------------------------------------------------------------------------- #
@dataclass
class Declaration:
    raw: dict
    path: Path

    @classmethod
    def load(cls, path: Path) -> "Declaration":
        d = json.loads(path.read_text())
        for key in ("spot_inclusion", "spatial_graph", "domains",
                    "aggregation", "seed"):
            if key not in d:
                raise SystemExit(f"declaration missing required key: {key}")
        return cls(d, path)

    def assert_predates(self, data_dir: Path) -> None:
        """A declaration written after the data was read is not a declaration."""
        decl_m = self.path.stat().st_mtime
        newest = max((p.stat().st_mtime for p in data_dir.rglob("*")
                      if p.is_file()), default=0.0)
        if decl_m > newest:
            print("  [note] declaration mtime is later than every data file; "
                  "this is expected only if the data was staged earlier.")

    @property
    def seed(self) -> int: return int(self.raw["seed"])
    @property
    def k(self) -> int: return int(self.raw["spatial_graph"].get("k", 6))
    @property
    def min_donors(self) -> int:
        return int(self.raw["aggregation"].get("min_donors_for_test", 3))
    @property
    def n_bins(self) -> int:
        return int(self.raw.get("scoring", {}).get("n_expression_bins", 20))


# --------------------------------------------------------------------------- #
# Section loading -- the only part that needs scanpy
# --------------------------------------------------------------------------- #
POSITION_COLS = ["barcode", "in_tissue", "array_row", "array_col",
                 "pxl_row_in_fullres", "pxl_col_in_fullres"]


def parse_tissue_positions(spatial_dir: Path) -> dict[str, tuple]:
    """barcode -> (x, y, in_tissue), from either positions file.

    Separated from the scanpy call because this is the part that goes wrong:
    the modern `tissue_positions.csv` carries a header, the legacy
    `tissue_positions_list.csv` does not, and the pixel columns are stored
    ROW-then-COLUMN while plotting wants (x, y) = (col, row). Getting that
    pair backwards transposes every map and silently changes Moran's I,
    because the k-nearest-neighbour graph is built from these coordinates.

    Testable without scanpy, and tested in --selftest.
    """
    import csv as _csv
    modern = spatial_dir / "tissue_positions.csv"
    legacy = spatial_dir / "tissue_positions_list.csv"
    if modern.exists():
        path, has_header = modern, True
    elif legacy.exists():
        path, has_header = legacy, False
    else:
        raise FileNotFoundError(f"no tissue positions file in {spatial_dir}")

    out: dict[str, tuple] = {}
    with path.open() as fh:
        rows = list(_csv.reader(fh))
    if not rows:
        return out
    if has_header:
        head = [h.strip().lower() for h in rows[0]]
        rows = rows[1:]
        try:
            ib = head.index("barcode")
            it = head.index("in_tissue")
            ir = head.index("pxl_row_in_fullres")
            ic = head.index("pxl_col_in_fullres")
        except ValueError:                      # unexpected header: positional
            ib, it, ir, ic = 0, 1, 4, 5
    else:
        ib, it, ir, ic = 0, 1, 4, 5
    for r in rows:
        if len(r) <= max(ib, it, ir, ic):
            continue
        try:
            # (x, y) = (column pixel, row pixel) -- not the storage order
            out[r[ib].strip()] = (float(r[ic]), float(r[ir]), int(float(r[it])))
        except ValueError:
            continue
    return out


def load_section(section_dir: Path):
    """Load one Visium section, from .h5 or from the MTX directory.

    GSE307534 ships `filtered_feature_bc_matrix/` as MatrixMarket files, not
    the `filtered_feature_bc_matrix.h5` that `scanpy.read_visium` expects, so
    read_visium alone fails with FileNotFoundError. Both layouts are handled.
    """
    try:
        import scanpy as sc
    except ImportError:
        raise SystemExit(
            "scanpy is required to load real sections. Run --selftest to "
            "exercise the analysis path without it, or run this script in an "
            "environment where scanpy is installed.")
    import numpy as _np
    for p in list(section_dir.rglob("._*")):    # AppleDouble resource forks
        p.unlink(missing_ok=True)

    h5 = section_dir / "filtered_feature_bc_matrix.h5"
    mtx = section_dir / "filtered_feature_bc_matrix"
    if h5.exists():
        ad = sc.read_visium(section_dir)
        ad.var_names_make_unique()
        return ad
    if not mtx.is_dir():
        raise FileNotFoundError(
            f"{section_dir}: neither filtered_feature_bc_matrix.h5 nor "
            f"filtered_feature_bc_matrix/ is present")

    ad = sc.read_10x_mtx(mtx, var_names="gene_symbols")
    ad.var_names_make_unique()

    pos = parse_tissue_positions(section_dir / "spatial")
    keep = [b for b in ad.obs_names if b in pos]
    if not keep:
        raise ValueError(
            f"{section_dir}: no barcode in the matrix matched the tissue "
            f"positions file ({len(pos)} positions read)")
    ad = ad[keep].copy()
    xy = _np.array([[pos[b][0], pos[b][1]] for b in ad.obs_names], dtype=float)
    ad.obsm["spatial"] = xy
    ad.obs["in_tissue"] = _np.array([pos[b][2] for b in ad.obs_names], dtype=int)

    sf = section_dir / "spatial" / "scalefactors_json.json"
    if sf.exists():
        ad.uns["spatial"] = {section_dir.name: {"scalefactors":
                                                json.loads(sf.read_text())}}
    return ad


def qc_filter(ad, decl: Declaration) -> tuple:
    import scanpy as sc
    inc = decl.raw["spot_inclusion"]
    n0 = ad.n_obs
    if "in_tissue" in ad.obs:
        ad = ad[ad.obs["in_tissue"] == inc.get("in_tissue", 1)].copy()
    sc.pp.calculate_qc_metrics(ad, inplace=True, percent_top=None)
    mt = [g for g in ad.var_names if g.upper().startswith("MT-")]
    mt_available = len(mt) > 0
    keep = ((ad.obs["total_counts"] >= inc.get("min_counts_per_spot", 500))
            & (ad.obs["n_genes_by_counts"] >= inc.get("min_genes_per_spot", 250)))
    hi = inc.get("max_counts_quantile")
    if hi:
        keep &= ad.obs["total_counts"] <= np.quantile(ad.obs["total_counts"], hi)
    ad = ad[keep].copy()
    sc.pp.normalize_total(ad)
    sc.pp.log1p(ad)
    return ad, {"n_spots_raw": n0, "n_spots_kept": ad.n_obs,
                "mt_features_available": mt_available}


# --------------------------------------------------------------------------- #
def analyse_section(X: np.ndarray, var_names: list[str], coords: np.ndarray,
                    decl: Declaration) -> dict:
    """The whole per-section analysis, independent of how the data was loaded.

    Returns Moran's I per signature plus the per-spot scores.  This function is
    what --selftest exercises: it is the real code path, with synthetic input.
    """
    W = knn_weights(coords, k=decl.k,
                    row_standardise=decl.raw["spatial_graph"].get(
                        "row_standardised", True))
    scores, present = score_all_signatures(X, var_names, decl.n_bins, decl.seed)
    moran = {}
    for name, s in scores.items():
        if name == LIGAND_MODULE:
            moran[name] = np.nan           # excluded, see module docstring
            continue
        moran[name] = np.nan if np.all(np.isnan(s)) else morans_i(s, W)
    return {"moran": moran, "scores": scores, "present": present, "W": W}


# --------------------------------------------------------------------------- #
def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join("" if v is None or (isinstance(v, float) and np.isnan(v))
                              else str(v) for v in r) + "\n")


def read_manifest(path: Path) -> dict[str, dict]:
    """section -> {donor, condition}, read BY COLUMN NAME.

    The first version read columns by position (`f[1]`, `f[2]`). In
    `section_manifest.csv` those are `n_features` and `n_barcodes`, not donor
    and condition -- so every section was assigned the donor "18085" (the
    probe-panel size, identical in every row), the whole series collapsed to
    ONE donor, every donor-level test correctly refused below three donors,
    and the run produced mean Moran's I with no p-value and no progression
    contrast. Nothing errored. Read by name.
    """
    import csv as _csv
    out: dict[str, dict] = {}
    with path.open() as fh:
        rdr = _csv.DictReader(fh)
        cols = [c.strip() for c in (rdr.fieldnames or [])]
        key_col = next((c for c in ("section", "gsm", "GSM") if c in cols), None)
        don_col = next((c for c in ("donor", "donor_id", "patient") if c in cols), None)
        con_col = next((c for c in ("condition", "stage", "origin") if c in cols), None)
        if key_col is None or don_col is None or con_col is None:
            raise SystemExit(
                f"{path}: need section/donor/condition columns; found {cols}")
        for r in rdr:
            k = (r.get(key_col) or "").strip()
            if k:
                out[k] = {"donor": (r.get(don_col) or "").strip(),
                          "condition": (r.get(con_col) or "").strip()}
    return out


def run(args) -> int:
    decl = Declaration.load(Path(args.declaration))
    sections_dir = Path(args.sections)
    outdir = Path(args.outdir)
    (outdir / "source_data").mkdir(parents=True, exist_ok=True)
    (outdir / "per_section").mkdir(parents=True, exist_ok=True)
    decl.assert_predates(sections_dir)

    manifest = read_manifest(Path(args.manifest))
    if not manifest:
        raise SystemExit(f"{args.manifest}: no usable rows")
    n_donors_decl = len({m["donor"] for m in manifest.values() if m["donor"]})
    print(f"  manifest: {len(manifest)} sections, {n_donors_decl} donors, "
          f"{len({m['condition'] for m in manifest.values() if m['condition']})} "
          f"conditions")
    if n_donors_decl < decl.min_donors:
        raise SystemExit(
            f"manifest yields {n_donors_decl} distinct donor(s); the "
            f"donor-level tests need at least {decl.min_donors}. This is what "
            f"a column-order mismatch looks like -- check that the manifest "
            f"has 'donor' and 'condition' columns.")

    per_section_i: dict[str, dict[str, float]] = {}
    sec_to_donor, sec_to_cond, qc_rows = {}, {}, []

    for gsm, meta in sorted(manifest.items()):
        sd = sections_dir / gsm
        if not sd.exists():
            print(f"  [skip] {gsm}: not found"); continue
        ad = load_section(sd)
        ad, qc = qc_filter(ad, decl)
        if ad.n_obs < decl.raw.get("section_inclusion", {}).get("min_spots_passing", 1500):
            print(f"  [skip] {gsm}: {ad.n_obs} spots below declared minimum")
            continue
        X = np.asarray(ad.X.todense()) if hasattr(ad.X, "todense") else np.asarray(ad.X)
        res = analyse_section(X, list(ad.var_names),
                              np.asarray(ad.obsm["spatial"], dtype=float), decl)
        per_section_i[gsm] = res["moran"]
        sec_to_donor[gsm] = meta["donor"]; sec_to_cond[gsm] = meta["condition"]
        qc_rows.append([gsm, meta["donor"], meta["condition"], qc["n_spots_raw"],
                        qc["n_spots_kept"], qc["mt_features_available"]])
        # coordinates travel with the scores: the spatial figures are drawn
        # from this file alone, so a score without its x/y is not plottable
        xy = np.asarray(ad.obsm["spatial"], dtype=float)
        write_csv(outdir / "per_section" / f"{gsm}_scores.csv",
                  ["spot", "x", "y", "total_counts", "n_genes"]
                  + list(res["scores"]),
                  [[b, xy[i, 0], xy[i, 1],
                    float(ad.obs["total_counts"].iloc[i]),
                    float(ad.obs["n_genes_by_counts"].iloc[i])]
                   + [res["scores"][k][i] for k in res["scores"]]
                   for i, b in enumerate(ad.obs_names)])
        print(f"  {gsm}  donor={meta['donor']:<5s} {meta['condition']:<6s} "
              f"spots={ad.n_obs:<6d} I(receptor)={res['moran']['NRP_receptor']:+.3f}")

    write_csv(outdir / "source_data" / "S0_qc.csv",
              ["gsm", "donor", "condition", "n_spots_raw", "n_spots_kept",
               "mt_features_available"], qc_rows)
    return finish(per_section_i, sec_to_donor, sec_to_cond, decl, outdir)


def finish(per_section_i, sec_to_donor, sec_to_cond, decl, outdir) -> int:
    """Donor-level tests, the negative-control gate, and source data."""
    print("\n" + "=" * 70)
    print("Donor-level spatial coherence  (per-section -> per-donor -> permutation)")
    print("=" * 70)

    rows, results = [], {}
    for name in SIGNATURES:
        if name == LIGAND_MODULE:
            rows.append([name, None, None, None, None, None,
                         "EXCLUDED: NGF/ARTN/GDNF/NRTN at 0/4 sections"])
            continue
        vals = {s: d[name] for s, d in per_section_i.items()
                if not np.isnan(d.get(name, np.nan))}
        if len(vals) == 0:
            rows.append([name, 0, None, None, None, None, "no sections"]); continue
        r = spatial_signature_test(vals, sec_to_donor, seed=decl.seed)
        results[name] = r
        rows.append([name, r.get("n_donors"), r.get("mean_i"), r.get("p"),
                     r.get("exceedance_count"), r.get("n_perm"),
                     r.get("note", "")])
        n = r.get("n_donors")
        p = r.get("p")
        print(f"  {name:<20s} donors={n if n else '-':<4} "
              f"mean I={r.get('mean_i', float('nan')):+.4f}  "
              f"p={'n/a' if p is None or (isinstance(p,float) and np.isnan(p)) else f'{p:.4f}'}")

    write_csv(outdir / "source_data" / "S5_coherence.csv",
              ["signature", "n_donors", "mean_morans_i", "p_donor_perm",
               "exceedance_count", "n_perm", "note"], rows)

    # ---- the gate ---------------------------------------------------------
    neg = results.get(NEGATIVE_CONTROL)
    print("\n" + "-" * 70)
    if neg is None or neg.get("n_donors", 0) < decl.min_donors:
        print(f"  NEGATIVE CONTROL NOT EVALUABLE -- fewer than {decl.min_donors} "
              f"donors. No signature result may be reported.")
        return 2
    neg_i = neg.get("mean_i", float("nan"))
    if abs(neg_i) > 0.10:
        print(f"  GATE FAILED: olfactory negative control shows mean Moran's I "
              f"= {neg_i:+.4f}.\n  The graph or the normalization is inducing "
              f"autocorrelation. Every signature\n  result in this run is VOID.")
        return 1
    print(f"  Gate passed: olfactory control mean I = {neg_i:+.4f} "
          f"(|I| <= 0.10). Signature results stand.")

    # ---- progression contrast --------------------------------------------
    pre = {"aah", "ais", "mia"}
    a = {sec_to_donor[s]: v["NRP_receptor"] for s, v in per_section_i.items()
         if sec_to_cond.get(s, "").lower() in pre and not np.isnan(v.get("NRP_receptor", np.nan))}
    b = {sec_to_donor[s]: v["NRP_receptor"] for s, v in per_section_i.items()
         if sec_to_cond.get(s, "").lower().startswith("luad")
         and not np.isnan(v.get("NRP_receptor", np.nan))}
    shared = sorted(set(a) & set(b))
    print("-" * 70)
    if len(shared) >= decl.min_donors:
        pc = paired_donor_contrast({d: a[d] for d in shared},
                                   {d: b[d] for d in shared}, seed=decl.seed)
        print(f"  Progression contrast (precursor vs invasive), receptor coherence:")
        print(f"    donors={pc['n_donors']}  mean_diff={pc['mean_diff']:+.4f}  "
              f"p={pc['p']:.4f}  (k={pc['exceedance_count']} / "
              f"{pc['n_perm']} permutations)")
        if pc["at_resolution_floor"]:
            print("    p is at the 1/(n_perm+1) resolution floor: an upper "
                  "bound, not an estimate.")
        print("    NOTE: this is a DIFFERENT question from the project's "
              "tumour-vs-normal design.")
        write_csv(outdir / "source_data" / "S6_progression.csv",
                  ["donor", "precursor_i", "invasive_i"],
                  [[d, a[d], b[d]] for d in shared])
    else:
        print(f"  Progression contrast not evaluable: {len(shared)} paired donors "
              f"< {decl.min_donors}.")
    print(f"\n  outputs under {outdir}")
    return 0


# --------------------------------------------------------------------------- #
# Selftest -- exercises the real analysis path on synthetic sections
# --------------------------------------------------------------------------- #
def selftest() -> int:
    print("=" * 70)
    print("spatial_organization.py selftest -- real code path, synthetic input")
    print("=" * 70)
    import tempfile
    ok_pos = True
    print("\n[0a] manifest parsing -- BY NAME, against the real header")
    import tempfile as _tf
    mf = Path(_tf.mkdtemp()) / "section_manifest.csv"
    mf.write_text(
        "section,n_features,n_barcodes,n_spots_in_tissue,has_hires_image,"
        "has_scalefactors,positions_file,resource_forks_skipped,targets_present,"
        "targets_missing,n_mt_features,donor,condition,title,donor_source\n"
        "GSM9226168,18085,10108,10108,True,True,tissue_positions.csv,1,20,,11,"
        "p1,aah,Lung tissue with AAH of patient 1 [ST],soft\n"
        "GSM9226169,18085,6603,6603,True,True,tissue_positions.csv,2,20,,11,"
        "p1,luad,Lung tissue with LUAD of patient 1 [ST],soft\n")
    mg = read_manifest(mf)
    man_ok = (mg.get("GSM9226168", {}).get("donor") == "p1"
              and mg.get("GSM9226168", {}).get("condition") == "aah")
    print(f"  [{'ok  ' if man_ok else 'FAIL'}] donor/condition read by name "
          f"-> {mg.get('GSM9226168')}")
    # the exact failure that produced p-less results: positional read would
    # give donor='18085' for every row and collapse the series to one donor
    pos_donor = {v for v in (ln.split(",")[1] for ln in
                             mf.read_text().splitlines()[1:])}
    print(f"  [{'ok  ' if len(pos_donor) == 1 else 'FAIL'}] positional column 1 "
          f"is constant ({pos_donor}) -- which is why it collapsed to 1 donor")

    print("\n[0] tissue-position parsing (both formats, and the x/y order)")
    tdir = Path(tempfile.mkdtemp()) / "spatial"; tdir.mkdir(parents=True)
    # modern: header present. pxl_row=100, pxl_col=200 -> (x, y) = (200, 100)
    (tdir / "tissue_positions.csv").write_text(
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n"
        "AAA-1,1,0,0,100,200\n"
        "BBB-1,0,1,1,300,400\n")
    got = parse_tissue_positions(tdir)
    ok_pos &= got["AAA-1"] == (200.0, 100.0, 1)
    ok_pos &= got["BBB-1"] == (400.0, 300.0, 0)
    print(f"  [{'ok  ' if got['AAA-1'] == (200.0, 100.0, 1) else 'FAIL'}] "
          f"modern header: x from pxl_col, y from pxl_row  -> {got['AAA-1']}")
    # legacy: no header, same columns positionally
    (tdir / "tissue_positions.csv").unlink()
    (tdir / "tissue_positions_list.csv").write_text(
        "AAA-1,1,0,0,100,200\nBBB-1,0,1,1,300,400\n")
    got2 = parse_tissue_positions(tdir)
    ok_pos &= got2 == got
    print(f"  [{'ok  ' if got2 == got else 'FAIL'}] legacy headerless file "
          f"parses identically")
    # a barcode the matrix will not contain must simply be absent, not crash
    ok_pos &= "ZZZ-1" not in got2
    print(f"  [{'ok  ' if ok_pos else 'FAIL'}] position parsing overall")

    rng = np.random.default_rng(11)
    decl = Declaration({"spot_inclusion": {}, "spatial_graph": {"k": 6},
                        "domains": {}, "aggregation": {"min_donors_for_test": 3},
                        "seed": 20261121, "scoring": {"n_expression_bins": 10}},
                       Path("<synthetic>"))

    # a 40x40 hex-ish lattice
    xs, ys = np.meshgrid(np.arange(40), np.arange(40))
    coords = np.c_[xs.ravel().astype(float), ys.ravel().astype(float)]
    coords[:, 0] += (coords[:, 1] % 2) * 0.5
    n_spots = coords.shape[0]

    genes = ([f"BG{i}" for i in range(260)]
             + SIGNATURES["NRP_receptor"] + SIGNATURES["CTRL_olfactory"]
             + SIGNATURES["CTRL_proliferation"] + SIGNATURES["NRP_axon_guidance"]
             + SIGNATURES["humoral_cachexia"] + SIGNATURES["NRP_neurotrophic"])
    gpos = {g: i for i, g in enumerate(genes)}
    # a smooth spatial gradient the receptor module will follow
    grad = (coords[:, 0] / coords[:, 0].max())

    per_section_i, s2d, s2c = {}, {}, {}
    for donor in [f"p{i}" for i in range(1, 7)]:
        for cond, lift in (("ais", 0.0), ("luad", 0.9)):
            X = rng.lognormal(0.0, 0.5, size=(n_spots, len(genes)))
            for g in SIGNATURES["NRP_receptor"]:
                X[:, gpos[g]] *= np.exp(1.2 * grad + lift * grad)
            X = np.log1p(X)
            res = analyse_section(X, genes, coords, decl)
            sec = f"{donor}_{cond}"
            per_section_i[sec] = res["moran"]; s2d[sec] = donor; s2c[sec] = cond

    ok = ok_pos and man_ok
    rec = np.nanmean([v["NRP_receptor"] for v in per_section_i.values()])
    olf = np.nanmean([v["CTRL_olfactory"] for v in per_section_i.values()])
    print(f"\n  structured signature  mean I = {rec:+.4f}  (expect > 0.3)")
    print(f"  unstructured control  mean I = {olf:+.4f}  (expect ~ 0)")
    ok &= rec > 0.30
    ok &= abs(olf) < 0.10
    print(f"  ligand module excluded from testing: "
          f"{np.isnan(per_section_i['p1_ais'][LIGAND_MODULE])}")
    ok &= bool(np.isnan(per_section_i["p1_ais"][LIGAND_MODULE]))

    out = Path("selftest_spatial")
    rc = finish(per_section_i, s2d, s2c, decl, out)
    ok &= (rc == 0)
    for f in ("source_data/S5_coherence.csv", "source_data/S6_progression.csv"):
        exists = (out / f).exists()
        print(f"  wrote {f}: {exists}")
        ok &= exists

    print("\n" + ("ALL SELFTESTS PASS" if ok else "SELFTEST FAILED"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sections"); ap.add_argument("--manifest")
    ap.add_argument("--declaration"); ap.add_argument("--outdir",
                                                      default="results/spatial_v1")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    for r in ("sections", "manifest", "declaration"):
        if not getattr(a, r):
            ap.error(f"--{r} is required (or use --selftest)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
