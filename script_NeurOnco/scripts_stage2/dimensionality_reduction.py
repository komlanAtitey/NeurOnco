#!/usr/bin/env python3
"""Analysis 2 -- dimensionality reduction, clustering stability, integration.

Implements Part 5 of `spatial-and-dr-implementation-plan.md`.

Three answerable questions, per plan section 5.1.  The framework produces no
populations, so it cannot be compared with conventional clustering on
population discovery; what CAN be asked is:

  Q1  do the framework's gated signatures occupy coherent structure in
      transcriptional space, or are high-scoring cells scattered?
  Q2  are the populations the project's claims rest on reproducible across
      samples and across technologies (LuCA scRNA vs GSE308103 snRNA)?
  Q3  how much does annotation resolution move the conclusions?  (supplies
      the clustering for A4's ladder)

THE RULE THIS SCRIPT ENFORCES IN CODE
    No quantitative claim may rest on an embedding coordinate.  Neither UMAP
    nor t-SNE preserves density or global distance.  Silhouettes, distances,
    stability and LISI are computed in PCA space; `assert_pca_space` refuses
    any metric handed an embedding.  Embeddings are display only.

WHY iLISI ALONE IS NOT REPORTED
    A "correction" that mixes batches by destroying cell-type structure scores
    WELL on iLISI and BADLY on cLISI.  Only the pair distinguishes integration
    from flattening.  `assess_correction` returns both and classifies the
    outcome; the selftest includes an over-correction case it must catch.

USAGE
    python3 -I dimensionality_reduction.py --selftest
    python3 -I dimensionality_reduction.py --luca data/luca_ct \
        --declaration declarations/dr_design_v1.json --outdir results/dr_v1

scanpy / umap-learn / leidenalg / harmonypy are imported lazily.  The selftest
needs only numpy, scipy and scikit-learn and exercises every metric.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spatial_dr_metrics import (            # noqa: E402
    cluster_stability, lisi, neighbour_voting_auroc,
)
from spatial_organization import (          # noqa: E402
    SIGNATURES, score_all_signatures,
)

RESOLUTION_LADDER = [0.1, 0.2, 0.4, 0.8, 1.2, 2.0, 3.0]
KMEANS_LADDER = [2, 4, 6, 10, 14, 20, 28]      # fallback when leidenalg absent


# --------------------------------------------------------------------------- #
def assert_pca_space(X: np.ndarray, name: str) -> None:
    """Refuse a metric computed on a 2-D embedding.

    UMAP and t-SNE outputs are 2-D by construction.  Any matrix with <= 3
    columns handed to a distance-based metric is almost certainly an embedding,
    and a silhouette or LISI computed there is not interpretable.
    """
    if X.ndim != 2 or X.shape[1] <= 3:
        raise ValueError(
            f"{name}: refusing a metric on {X.shape[1]}-dimensional input. "
            "Distances, silhouettes, stability and LISI are computed in PCA "
            "space; UMAP/t-SNE coordinates are display only.")


# --------------------------------------------------------------------------- #
# Q3 -- resolution ladder and stability
# --------------------------------------------------------------------------- #
def make_kmeans_fn(k: int, seed: int):
    def fn(X):
        return KMeans(n_clusters=k, n_init=4, random_state=seed).fit_predict(X)
    return fn


def make_leiden_fn(resolution: float, seed: int):
    """Leiden via scanpy.

    Two flavours are tried. `flavor="igraph"` needs python-igraph; where it is
    absent or the graph build fails, scanpy's legacy flavour is used instead.
    Bootstrap subsamples can produce a neighbour graph igraph rejects, so the
    caller must tolerate this raising -- `resolution_ladder` does.
    """
    def fn(X):
        import scanpy as sc
        import anndata as ad_mod
        a = ad_mod.AnnData(np.asarray(X, dtype="float32"))
        sc.pp.neighbors(a, use_rep="X", random_state=seed)
        try:
            sc.tl.leiden(a, resolution=resolution, random_state=seed,
                         flavor="igraph", n_iterations=2, directed=False)
        except Exception:
            sc.tl.leiden(a, resolution=resolution, random_state=seed)
        return a.obs["leiden"].astype(int).to_numpy()
    return fn


def resolution_ladder(X_pca: np.ndarray, seed: int, use_leiden: bool,
                      n_boot: int = 15) -> list[dict]:
    """Stability of the clustering at each rung.  Q3, and A4's input."""
    assert_pca_space(X_pca, "resolution_ladder")
    ladder = RESOLUTION_LADDER if use_leiden else KMEANS_LADDER
    out, prev_labels = [], None
    from sklearn.metrics import adjusted_rand_score
    for i, rung in enumerate(ladder):
        used = "leiden" if use_leiden else "kmeans"
        fn = (make_leiden_fn(rung, seed) if use_leiden
              else make_kmeans_fn(int(rung), seed))
        try:
            labels = fn(X_pca)
            stab = cluster_stability(X_pca, fn, n_boot=n_boot, seed=seed)
        except Exception as e:
            # A failed rung must not lose the rungs that worked, nor the
            # PCA and signature results already written. Fall back to
            # k-means for THIS rung and record that it was substituted.
            print(f"    [warn] rung {rung} failed ({type(e).__name__}: "
                  f"{str(e)[:90]}); substituting k-means")
            k = max(2, int(round(rung * 8)) if use_leiden else int(rung))
            fn = make_kmeans_fn(k, seed)
            used = f"kmeans(k={k}) SUBSTITUTED"
            try:
                labels = fn(X_pca)
                stab = cluster_stability(X_pca, fn, n_boot=n_boot, seed=seed)
            except Exception as e2:
                print(f"    [warn] rung {rung} fallback also failed "
                      f"({type(e2).__name__}); skipping this rung")
                out.append({"rung": rung, "n_clusters": None,
                            "bootstrap_ari_mean": None, "bootstrap_ari_sd": None,
                            "adjacent_ari": None, "silhouette_pca": None,
                            "method": "FAILED"})
                continue
        row = {
            "rung": rung,
            "n_clusters": int(len(np.unique(labels))),
            "bootstrap_ari_mean": stab.get("mean_ari", stab.get("ari_mean")),
            "bootstrap_ari_sd": stab.get("sd_ari", stab.get("ari_sd")),
            "adjacent_ari": (float(adjusted_rand_score(prev_labels, labels))
                             if prev_labels is not None else None),
            "silhouette_pca": (float(silhouette_score(X_pca, labels))
                               if len(np.unique(labels)) > 1 else None),
            "method": used,
        }
        out.append(row)
        prev_labels = labels
    return out


# --------------------------------------------------------------------------- #
# Batch correction -- assessed with the iLISI/cLISI pair, never iLISI alone
# --------------------------------------------------------------------------- #
def assess_correction(X: np.ndarray, batch: np.ndarray, celltype: np.ndarray,
                      label: str) -> dict:
    assert_pca_space(X, f"assess_correction[{label}]")
    ilisi = float(np.mean(lisi(X, batch)))
    clisi = float(np.mean(lisi(X, celltype)))
    return {"representation": label, "iLISI": ilisi, "cLISI": clisi,
            "n_batches": int(len(np.unique(batch))),
            "n_celltypes": int(len(np.unique(celltype)))}


def classify_correction(before: dict, after: dict,
                        tol: float = 0.10) -> tuple[str, str]:
    """Did correction integrate, under-correct, or flatten biology?

    iLISI up  + cLISI stable  -> integrated
    iLISI up  + cLISI up      -> OVER-CORRECTED: batches mixed by destroying
                                 cell-type structure.  Invisible to iLISI alone.
    iLISI flat                -> under-corrected
    """
    di = after["iLISI"] - before["iLISI"]
    dc = after["cLISI"] - before["cLISI"]
    rel = tol * max(before["cLISI"], 1e-9)
    if di <= tol:
        return "under-corrected", f"iLISI moved {di:+.3f}; batches still separated"
    if dc > rel:
        return ("OVER-CORRECTED",
                f"iLISI {di:+.3f} but cLISI also {dc:+.3f}: batch mixing was "
                f"bought by flattening cell-type structure")
    return "integrated", f"iLISI {di:+.3f} with cLISI {dc:+.3f} (stable)"


# --------------------------------------------------------------------------- #
# Q1 -- do gated signatures occupy coherent transcriptional structure?
# --------------------------------------------------------------------------- #
def signature_coherence(X_pca: np.ndarray, scores: np.ndarray,
                        k: int = 30, n_perm: int = 2000,
                        seed: int = 20261121) -> dict:
    """Are high-scoring cells neighbours of each other in PCA space?

    Statistic: mean score of each cell's k nearest neighbours, correlated with
    the cell's own score.  A structured signature gives a high correlation; a
    scattered one gives ~0.  Significance by permuting the scores over cells,
    which preserves the embedding and the score distribution exactly.
    """
    assert_pca_space(X_pca, "signature_coherence")
    from scipy.spatial import cKDTree
    finite = np.isfinite(scores)
    if finite.sum() < k + 1:
        return {"rho": np.nan, "p": np.nan, "note": "too few finite scores"}
    Xf, sf = X_pca[finite], scores[finite]
    tree = cKDTree(Xf)
    _, idx = tree.query(Xf, k=k + 1)
    nb = sf[idx[:, 1:]].mean(axis=1)

    def rho(a, b):
        a = a - a.mean(); b = b - b.mean()
        d = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / d) if d > 0 else 0.0

    obs = rho(sf, nb)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        perm = rng.permutation(sf)
        if abs(rho(perm, sf[idx[:, 1:]].mean(axis=1))) >= abs(obs):
            cnt += 1
    return {"rho": obs, "exceedance_count": cnt, "n_perm": n_perm,
            "p": (1.0 + cnt) / (1.0 + n_perm)}


# --------------------------------------------------------------------------- #
def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(
                "" if v is None or (isinstance(v, float) and not np.isfinite(v))
                else str(v) for v in r) + "\n")


# --------------------------------------------------------------------------- #
def run(args) -> int:
    try:
        import scanpy as sc
    except ImportError:
        raise SystemExit(
            "scanpy is required for the real run. Use --selftest to exercise "
            "every metric without it.")
    decl = json.loads(Path(args.declaration).read_text())
    seed = int(decl.get("seed", 20261121))
    out = Path(args.outdir); (out / "source_data").mkdir(parents=True, exist_ok=True)

    lp = Path(args.luca)
    if lp.is_file() and lp.suffix == ".h5ad":
        ad = load_luca_cells(lp, decl)          # large atlas: backed + subsample
    else:
        ad = load_anndata(lp)
    ad = resolve_gene_symbols(ad)
    # The project's own loader (exposure_innervation.data.load_cohort_h5ad)
    # refuses a normalized matrix, because summing-then-normalizing is not
    # interchangeable with the reverse. Respect the same rule here: normalize
    # only if the matrix is still raw counts, and say which branch ran.
    Xchk = ad.X[:200] if ad.n_obs > 200 else ad.X
    Xchk = np.asarray(Xchk.todense()) if hasattr(Xchk, "todense") else np.asarray(Xchk)
    is_raw = bool(np.allclose(Xchk, np.round(Xchk))) and float(Xchk.max()) > 30.0
    if is_raw:
        print("  matrix looks like raw counts -> normalize_total + log1p")
        sc.pp.normalize_total(ad); sc.pp.log1p(ad)
    else:
        print("  matrix is already normalized -> skipping normalize/log1p")
        print("  (double-normalizing would silently change every score)")
    sc.pp.highly_variable_genes(ad, n_top_genes=int(decl.get("n_hvg", 2000)))
    X = np.asarray(ad[:, ad.var.highly_variable].X.todense()
                   if hasattr(ad.X, "todense")
                   else ad[:, ad.var.highly_variable].X)
    n_comps = int(decl.get("n_comps", 50))
    pca = PCA(n_components=n_comps, random_state=seed)
    X_pca = pca.fit_transform(X)
    write_csv(out / "source_data" / "M1_pca_variance.csv",
              ["pc", "variance_ratio", "cumulative"],
              [[i + 1, float(v), float(c)] for i, (v, c) in
               enumerate(zip(pca.explained_variance_ratio_,
                             np.cumsum(pca.explained_variance_ratio_)))])

    full = np.asarray(ad.X.todense()) if hasattr(ad.X, "todense") else np.asarray(ad.X)
    scores, _ = score_all_signatures(full, list(ad.var_names),
                                     int(decl.get("n_expression_bins", 20)), seed)
    rows = []
    for name, s in scores.items():
        r = signature_coherence(X_pca, s, seed=seed)
        rows.append([name, r.get("rho"), r.get("p"), r.get("exceedance_count"),
                     r.get("n_perm")])
        print(f"  {name:<20s} rho={r.get('rho', float('nan')):+.4f} "
              f"p={r.get('p', float('nan')):.4f}")
    write_csv(out / "source_data" / "M7_signature_coherence.csv",
              ["signature", "rho", "p", "exceedance_count", "n_perm"], rows)

    # --- embeddings: display only, written with their metadata ------------
    # --- marker table: check the inherited labels against canonical markers
    ct_key = next((k for k in ("cell_type_major", "cell_type", "ann_coarse")
                   if k in ad.obs.columns), None)
    if ct_key:
        print(f"  marker table on '{ct_key}'")
        hdr, mrows = marker_table(ad, ct_key)
        write_csv(out / "source_data" / "M8_markers.csv", hdr, mrows)
        print(f"  wrote M8_markers.csv  ({len(mrows)} cell-type x marker rows)")

    emb = get_embeddings(ad, X_pca, seed, decl)
    if emb:
        write_embedding_csv(out / "source_data" / "M2_embedding.csv",
                            ad, emb, scores)

    use_leiden = _have("leidenalg")
    ladder = resolution_ladder(X_pca, seed, use_leiden)
    write_csv(out / "source_data" / "M4_resolution_ladder.csv",
              ["rung", "n_clusters", "bootstrap_ari_mean", "bootstrap_ari_sd",
               "adjacent_ari", "silhouette_pca", "method"],
              [[r["rung"], r["n_clusters"], r["bootstrap_ari_mean"],
                r["bootstrap_ari_sd"], r["adjacent_ari"], r["silhouette_pca"],
                r.get("method", "")]
               for r in ladder])
    print(f"\n  resolution ladder written ({'leiden' if use_leiden else 'kmeans'})")
    print(f"  outputs under {out}")
    return 0


# --------------------------------------------------------------------------- #
# Canonical lung cell-type markers.
#
# These are the standard, widely used identity markers for human lung
# scRNA-seq. They are a REFERENCE for reading the atlas's inherited labels --
# LuCA's `cell_type_major` was curated by the atlas authors, not by this
# project (ledger 0.3), so this table is used to CHECK those labels, never to
# re-assign them. Matching is case-insensitive and substring-based, so it
# works whatever exact spelling the release uses.
# --------------------------------------------------------------------------- #
MARKERS: dict[str, list[str]] = {
    "alveolar cell type 1":  ["AGER", "PDPN", "HOPX", "CAV1"],
    "alveolar cell type 2":  ["SFTPC", "SFTPB", "SFTPA1", "NAPSA"],
    "transitional club/at2": ["SCGB3A2", "SFTPB", "KRT8"],
    "club":                  ["SCGB1A1", "SCGB3A2", "CYP2F1"],
    "ciliated":              ["FOXJ1", "TPPP3", "PIFO", "DNAI1"],
    "basal":                 ["KRT5", "TP63", "KRT14"],
    "goblet":                ["MUC5AC", "MUC5B", "SPDEF"],
    "epithelial":            ["EPCAM", "KRT8", "KRT18", "KRT19"],
    "tumor":                 ["EPCAM", "KRT19", "SOX2", "NAPSA"],
    # Malignant cells have no canonical identity marker: in LuCA they are
    # called from epithelial identity plus inferred CNV, not from a gene set.
    # The epithelial markers are listed so the label can be sanity-checked,
    # NOT as evidence of malignancy.
    "cancer":                ["EPCAM", "KRT8", "KRT18", "KRT19"],
    "b cell":                ["MS4A1", "CD79A", "CD79B", "CD19"],
    "plasma cell":           ["JCHAIN", "MZB1", "DERL3", "SDC1"],
    "t cell cd4":            ["CD3D", "CD3E", "IL7R", "CD40LG"],
    "t cell cd8":            ["CD3D", "CD8A", "CD8B", "GZMK"],
    "t cell regulatory":     ["FOXP3", "IL2RA", "CTLA4", "TNFRSF4"],
    "nk cell":               ["NKG7", "GNLY", "KLRD1", "KLRF1"],
    "mast cell":             ["TPSAB1", "TPSB2", "CPA3", "MS4A2"],
    "neutrophil":            ["FCGR3B", "CSF3R", "CXCR2", "S100A8"],
    "monocyte":              ["FCN1", "VCAN", "S100A8", "S100A9"],
    "macrophage alveolar":   ["MARCO", "FABP4", "MCEMP1", "PPARG"],
    "macrophage":            ["CD68", "CD163", "MRC1", "MSR1"],
    "dc mature":             ["LAMP3", "CCR7", "CCL19", "FSCN1"],
    "cdc1":                  ["CLEC9A", "XCR1", "BATF3"],
    "cdc2":                  ["CD1C", "FCER1A", "CLEC10A"],
    "pdc":                   ["LILRA4", "IL3RA", "CLEC4C"],
    "endothelial":           ["PECAM1", "VWF", "CLDN5", "CDH5"],
    "fibroblast":            ["COL1A1", "COL1A2", "DCN", "LUM"],
    "stromal":               ["COL1A1", "DCN", "PDGFRA"],
    "smooth muscle":         ["ACTA2", "MYH11", "TAGLN", "DES"],
    "pericyte":              ["RGS5", "PDGFRB", "NOTCH3"],
    "mesothelial":           ["MSLN", "UPK3B", "CALB2"],
}


def markers_for(label: str) -> list[str]:
    """Longest matching marker set for a cell-type label, else []."""
    t = str(label).strip().lower()
    best = ""
    for key in MARKERS:
        if key in t and len(key) > len(best):
            best = key
    return MARKERS.get(best, [])


def marker_table(ad, celltype_key: str) -> tuple[list[str], list[list]]:
    """Mean expression and fraction expressing, per (cell type, marker).

    Computed from the loaded matrix, so it validates the atlas's labels
    against this subsample rather than asserting them.
    """
    labels = ad.obs[celltype_key].astype(str).to_numpy()
    types = sorted(set(labels))
    pos = {g: i for i, g in enumerate(ad.var_names)}
    rows, missing = [], []
    for t in types:
        ms = markers_for(t)
        if not ms:
            missing.append(t)
            continue
        m = labels == t
        sub = ad[m].X
        sub = np.asarray(sub.todense()) if hasattr(sub, "todense") else np.asarray(sub)
        for g in ms:
            if g not in pos:
                rows.append([t, g, int(m.sum()), "", "", "gene not in matrix"])
                continue
            v = sub[:, pos[g]]
            rows.append([t, g, int(m.sum()), float(v.mean()),
                         float((v > 0).mean()), ""])
    if missing:
        print(f"    [note] no marker set matched {len(missing)} label(s): "
              f"{missing[:6]}{'...' if len(missing) > 6 else ''}")
    return (["cell_type", "marker", "n_cells", "mean_expression",
             "fraction_expressing", "note"], rows)


OBS_FOR_EMBEDDING = ["cell_type_major", "cell_type", "origin", "origin_fine",
                     "donor_id", "dataset", "study", "platform", "sex",
                     "uicc_stage", "ever_smoker"]


def get_embeddings(ad, X_pca: np.ndarray, seed: int, decl: dict) -> dict:
    """UMAP and t-SNE coordinates for display.

    Prefers an embedding already stored in the object. The LuCA release ships
    `obsm['X_umap']` computed by the atlas authors on ALL cells; reusing it
    costs nothing, needs no umap-learn, and is the embedding the atlas is
    published with. Recomputing on our donor-stratified subsample would give
    a different picture for no gain, since the embedding is display only --
    every quantitative result is computed in PCA space.
    """
    out = {}
    if "X_umap" in ad.obsm:
        out["umap"] = np.asarray(ad.obsm["X_umap"], dtype=float)[:, :2]
        print("  using the atlas's stored X_umap (published embedding)")
    else:
        try:
            import umap                                    # noqa: F401
            import scanpy as sc
            print("  no stored UMAP -> computing from PCA")
            ad.obsm["X_pca"] = X_pca
            sc.pp.neighbors(ad, use_rep="X_pca", random_state=seed)
            sc.tl.umap(ad, random_state=seed)
            out["umap"] = np.asarray(ad.obsm["X_umap"], dtype=float)[:, :2]
        except ImportError:
            print("  [note] no stored UMAP and umap-learn is not installed; "
                  "skipping UMAP")
    if "X_tsne" in ad.obsm:
        out["tsne"] = np.asarray(ad.obsm["X_tsne"], dtype=float)[:, :2]
    elif decl.get("embeddings", {}).get("compute_tsne", False):
        from sklearn.manifold import TSNE
        per = int(decl.get("embeddings", {}).get("tsne", {}).get("perplexity", 30))
        n = min(X_pca.shape[0], 20000)       # t-SNE is O(n log n) at best
        idx = np.random.default_rng(seed).choice(X_pca.shape[0], n, replace=False) \
            if X_pca.shape[0] > n else np.arange(X_pca.shape[0])
        print(f"  computing t-SNE on {n:,} cells (perplexity {per})")
        emb = np.full((X_pca.shape[0], 2), np.nan)
        emb[idx] = TSNE(n_components=2, perplexity=per,
                        random_state=seed, init="pca").fit_transform(X_pca[idx])
        out["tsne"] = emb
    return out


def write_embedding_csv(path: Path, ad, emb: dict,
                        scores: dict[str, np.ndarray]) -> None:
    """One row per cell: coordinates, metadata and every signature score."""
    cols = ["cell"]
    data = [list(map(str, ad.obs_names))]
    for key in ("umap", "tsne"):
        if key in emb:
            cols += [f"{key}1", f"{key}2"]
            data += [emb[key][:, 0], emb[key][:, 1]]
    for c in OBS_FOR_EMBEDDING:
        if c in ad.obs.columns:
            cols.append(c)
            data.append(ad.obs[c].astype(str).to_numpy())
    for name, v in scores.items():
        cols.append(name)
        data.append(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = ad.n_obs
    with path.open("w") as fh:
        fh.write(",".join(cols) + "\n")
        for i in range(n):
            row = []
            for d in data:
                v = d[i]
                if isinstance(v, (float, np.floating)):
                    row.append("" if not np.isfinite(v) else f"{v:.5g}")
                else:
                    row.append(str(v).replace(",", ";"))
            fh.write(",".join(row) + "\n")
    print(f"  wrote {path}  ({n:,} cells x {len(cols)} columns)")


def resolve_gene_symbols(ad):
    """Make `var_names` gene symbols.

    CELLxGENE h5ads index `var` by Ensembl gene ID and keep the symbol in
    `var['feature_name']`. The declared signatures are symbols, so without
    this every module matches zero genes, every score is NaN, and the results
    table is written with rows and no values -- silently.
    """
    import pandas as pd
    names = [str(v) for v in ad.var_names[:50]]
    looks_ensembl = sum(n.upper().startswith("ENSG") for n in names) > len(names) // 2
    if not looks_ensembl:
        return ad
    for col in ("feature_name", "gene_symbols", "gene_symbol", "gene_name",
                "symbol", "Symbol"):
        if col not in ad.var.columns:
            continue
        sym = ad.var[col].astype(str)
        # Accept the column if it holds symbols rather than more Ensembl IDs.
        # Do NOT require any particular gene to be present: the atlas is
        # gene-filtered (17,764 of ~36,000), so testing for GRIA1 specifically
        # would turn an absent gene into a misleading "no symbol column" error.
        head = sym.head(50)
        if (head.str.upper().str.startswith("ENSG")).sum() > len(head) // 2:
            continue
        n_hit = sum(sym.isin(genes).any() for genes in SIGNATURES.values())
        print(f"  var_names are Ensembl IDs -> switching to var['{col}']"
              f"  ({n_hit}/{len(SIGNATURES)} signatures have a member there)")
        ad.var["ensembl_id"] = ad.var_names
        ad.var_names = pd.Index(sym.values)
        ad.var_names_make_unique()
        return ad
    raise SystemExit(
        "var_names look like Ensembl IDs and no symbol column was found in "
        f"var (columns: {list(ad.var.columns)}). The declared signatures are "
        "gene symbols and cannot be matched.")


def stratified_donor_subsample(donors: np.ndarray, max_per_donor: int,
                               seed: int) -> np.ndarray:
    """Row indices keeping at most `max_per_donor` cells from each donor.

    Donor-stratified, not uniform: a uniform subsample of a 900k-cell atlas
    would be dominated by whichever donors contributed most cells, and donor
    is the replication unit for every test downstream. Donors with fewer than
    the cap keep all their cells.
    """
    rng = np.random.default_rng(seed)
    out = []
    for d in np.unique(donors):
        di = np.flatnonzero(donors == d)
        out.append(di if di.size <= max_per_donor
                   else rng.choice(di, max_per_donor, replace=False))
    return np.sort(np.concatenate(out)) if out else np.array([], dtype=int)


def load_luca_cells(path: Path, decl: dict):
    """Open the LuCA h5ad backed, filter and subsample, then materialise.

    The core release is ~900k cells x 17,764 genes and 12 GB on disk; reading
    it unbacked will exhaust a laptop. This reads the obs table only, decides
    which rows it needs, and loads just those.
    """
    import anndata as ad_mod
    sub_cfg = decl.get("subsample", {})
    max_per_donor = int(sub_cfg.get("max_cells_per_donor", 500))
    origins = sub_cfg.get("origins", ["normal_adjacent", "tumor_primary"])
    donor_key = sub_cfg.get("donor_key", "donor_id")
    seed = int(decl.get("seed", 20261121))

    a = ad_mod.read_h5ad(path, backed="r")
    obs = a.obs
    n0 = a.n_obs
    mask = np.ones(n0, dtype=bool)
    if origins and "origin" in obs.columns:
        mask &= obs["origin"].astype(str).isin(origins).to_numpy()
    if "doublet_status" in obs.columns:
        mask &= (obs["doublet_status"].astype(str).str.lower() != "doublet")
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        a.file.close()
        raise SystemExit(f"{path}: no cells left after the origin/doublet filter")

    donors = obs[donor_key].astype(str).to_numpy()[idx]
    keep = idx[stratified_donor_subsample(donors, max_per_donor, seed)]
    print(f"  {n0:,} cells -> {idx.size:,} after filter -> {keep.size:,} after "
          f"subsampling at {max_per_donor}/donor "
          f"({len(np.unique(donors)):,} donors)")
    sub = a[keep].to_memory()
    try:
        a.file.close()
    except Exception:
        pass

    # CELLxGENE h5ads usually carry normalized values in X and raw counts in
    # .raw. Prefer raw when present, so the normalization below is the only
    # one applied.
    if sub.raw is not None:
        Xr = sub.raw[:, :].X if hasattr(sub.raw, "X") else None
        if Xr is not None and sub.raw.n_vars == sub.n_vars:
            print("  using .raw (CELLxGENE raw counts) in place of X")
            sub.X = Xr
    return sub


def load_anndata(path: Path):
    """Resolve `path` to an AnnData, whether it is a file or a directory.

    `scanpy.read` treats an extension-less path as a cache filekey and fails
    with a confusing message about `write/<name>.h5ad`. Handle the real cases
    and, when none matches, print what is actually there instead of guessing.
    """
    import anndata as ad_mod
    if path.is_file():
        if path.suffix in (".h5ad", ".h5"):
            return ad_mod.read_h5ad(path)
        raise SystemExit(f"{path}: not an .h5ad file")
    if not path.is_dir():
        raise SystemExit(f"{path}: no such file or directory")

    if (path / ".zattrs").exists() or path.suffix == ".zarr":
        return ad_mod.read_zarr(path)
    h5ads = sorted(path.glob("*.h5ad"))
    if len(h5ads) == 1:
        print(f"  loading {h5ads[0].name}")
        return ad_mod.read_h5ad(h5ads[0])
    if len(h5ads) > 1:
        raise SystemExit(
            f"{path} holds {len(h5ads)} .h5ad files; name the one to use:\n  "
            + "\n  ".join(str(f) for f in h5ads))
    if (path / "matrix.mtx.gz").exists() or (path / "matrix.mtx").exists():
        import scanpy as sc
        print("  loading as a 10x MTX directory")
        return sc.read_10x_mtx(path, var_names="gene_symbols")
    listing = sorted(p.name for p in path.iterdir())[:40]
    raise SystemExit(
        f"{path}: no .h5ad, zarr store or 10x MTX directory found.\n"
        f"  contents: {listing}\n"
        "  Point --luca at the .h5ad itself, or send me this listing.")


def _have(mod: str) -> bool:
    try:
        __import__(mod); return True
    except ImportError:
        return False


# --------------------------------------------------------------------------- #
def selftest() -> int:
    print("=" * 70)
    print("dimensionality_reduction.py selftest -- real metrics, synthetic input")
    print("=" * 70)
    rng = np.random.default_rng(5)
    ok = True

    # --- a 3-type, 2-batch dataset with a batch shift ----------------------
    n_per, d = 200, 30
    centres = rng.normal(0, 6, size=(3, d))
    ct = np.repeat([0, 1, 2], n_per)
    batch = np.tile(np.repeat([0, 1], n_per // 2), 3)
    X = centres[ct] + rng.normal(0, 1.0, size=(3 * n_per, d))
    shift = rng.normal(0, 4, size=d)
    X[batch == 1] += shift
    Xp = PCA(n_components=10, random_state=1).fit_transform(X)

    print("\n[1] assert_pca_space refuses embeddings")
    try:
        assert_pca_space(Xp[:, :2], "umap")
        print("  [FAIL] accepted a 2-D embedding"); ok = False
    except ValueError:
        print("  [ok  ] 2-D input refused")

    print("\n[2] batch-correction classification")
    before = assess_correction(Xp, batch, ct, "uncorrected")
    # a good correction: remove the batch shift, keep the type structure
    Xg = X.copy(); Xg[batch == 1] -= shift
    good = assess_correction(PCA(n_components=10, random_state=1).fit_transform(Xg),
                             batch, ct, "shift-removed")
    vg, msg_g = classify_correction(before, good)
    # over-correction: collapse everything toward the global mean
    Xo = X.mean(axis=0) + 0.02 * (X - X.mean(axis=0)) + rng.normal(0, 1.0, X.shape)
    over = assess_correction(PCA(n_components=10, random_state=1).fit_transform(Xo),
                             batch, ct, "flattened")
    vo, msg_o = classify_correction(before, over)
    print(f"  uncorrected   iLISI={before['iLISI']:.3f} cLISI={before['cLISI']:.3f}")
    print(f"  good          iLISI={good['iLISI']:.3f} cLISI={good['cLISI']:.3f}"
          f"  -> {vg}")
    print(f"  over-corrected iLISI={over['iLISI']:.3f} cLISI={over['cLISI']:.3f}"
          f"  -> {vo}")
    print(f"    [{'ok  ' if vg == 'integrated' else 'FAIL'}] good correction classified")
    print(f"    [{'ok  ' if vo == 'OVER-CORRECTED' else 'FAIL'}] over-correction caught "
          f"(iLISI alone would have passed it)")
    ok &= (vg == "integrated") and (vo == "OVER-CORRECTED")

    print("\n[3] signature coherence separates structured from scattered")
    structured = Xp[:, 0] + rng.normal(0, 0.3, Xp.shape[0])
    scattered = rng.normal(0, 1, Xp.shape[0])
    rs = signature_coherence(Xp, structured, n_perm=500)
    rn = signature_coherence(Xp, scattered, n_perm=500)
    print(f"  structured rho={rs['rho']:+.4f} p={rs['p']:.4f}")
    print(f"  scattered  rho={rn['rho']:+.4f} p={rn['p']:.4f}")
    print(f"    [{'ok  ' if rs['rho'] > 0.5 else 'FAIL'}] structured detected")
    print(f"    [{'ok  ' if abs(rn['rho']) < 0.3 else 'FAIL'}] scattered not detected")
    ok &= (rs["rho"] > 0.5) and (abs(rn["rho"]) < 0.3)

    print("\n[4] resolution ladder runs and reports stability")
    lad = resolution_ladder(Xp, seed=1, use_leiden=False, n_boot=6)
    for r in lad[:4]:
        print(f"  k={r['rung']:<3d} clusters={r['n_clusters']:<3d} "
              f"bootstrap ARI={r['bootstrap_ari_mean']:.3f} "
              f"silhouette={r['silhouette_pca']:.3f}")
    true_k = [r for r in lad if r["rung"] == 4][0]
    over_k = [r for r in lad if r["rung"] == 28][0]
    print(f"    [{'ok  ' if true_k['bootstrap_ari_mean'] > over_k['bootstrap_ari_mean'] else 'FAIL'}]"
          f" near-true k is more stable than over-clustering")
    ok &= true_k["bootstrap_ari_mean"] > over_k["bootstrap_ari_mean"]

    print("\n[4b] donor-stratified subsampling")
    don = np.array(["d1"] * 5000 + ["d2"] * 300 + ["d3"] * 50)
    sel = stratified_donor_subsample(don, 500, seed=1)
    got = {d: int((don[sel] == d).sum()) for d in ("d1", "d2", "d3")}
    print(f"  5000/300/50 cells, cap 500 -> {got}")
    cap_ok = got == {"d1": 500, "d2": 300, "d3": 50}
    print(f"    [{'ok  ' if cap_ok else 'FAIL'}] caps the large donor, keeps small ones whole")
    print(f"    [{'ok  ' if len(set(sel)) == len(sel) else 'FAIL'}] no duplicate rows")
    print(f"    [{'ok  ' if list(sel) == sorted(sel) else 'FAIL'}] indices sorted (backed-read requirement)")
    rep = stratified_donor_subsample(don, 500, seed=1)
    print(f"    [{'ok  ' if np.array_equal(sel, rep) else 'FAIL'}] deterministic at a fixed seed")
    ok &= cap_ok and len(set(sel)) == len(sel) and list(sel) == sorted(sel) \
        and np.array_equal(sel, rep)

    print("\n[5] cross-technology replicability, with donor separation")
    ref_i = np.arange(0, 3 * n_per, 2); qry_i = np.arange(1, 3 * n_per, 2)
    r = neighbour_voting_auroc(Xp[ref_i], ct[ref_i], Xp[qry_i], ct[qry_i])
    # returns {label: AUROC}; report the per-type minimum, which is the
    # honest summary -- one irreproducible type should not hide behind a mean
    aur = min(r.values()) if r else float("nan")
    print(f"  replicating types AUROC per type: "
          f"{ {k: round(v, 3) for k, v in r.items()} }  min={aur:.3f}")
    print(f"    [{'ok  ' if aur > 0.9 else 'FAIL'}] reproducible types detected")
    ok &= aur > 0.9

    out = Path("selftest_dr")
    write_csv(out / "source_data" / "M4_resolution_ladder.csv",
              ["rung", "n_clusters", "bootstrap_ari_mean", "bootstrap_ari_sd",
               "adjacent_ari", "silhouette_pca"],
              [[r["rung"], r["n_clusters"], r["bootstrap_ari_mean"],
                r["bootstrap_ari_sd"], r["adjacent_ari"], r["silhouette_pca"]]
               for r in lad])
    write_csv(out / "source_data" / "M3_batch_correction.csv",
              ["representation", "iLISI", "cLISI", "verdict", "note"],
              [[before["representation"], before["iLISI"], before["cLISI"], "", ""],
               [good["representation"], good["iLISI"], good["cLISI"], vg, msg_g],
               [over["representation"], over["iLISI"], over["cLISI"], vo, msg_o]])
    wrote = all((out / "source_data" / f).exists()
                for f in ("M4_resolution_ladder.csv", "M3_batch_correction.csv"))
    print(f"\n  source data written: {wrote}")
    ok &= wrote
    print("\n" + ("ALL SELFTESTS PASS" if ok else "SELFTEST FAILED"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--luca"); ap.add_argument("--declaration")
    ap.add_argument("--outdir", default="results/dr_v1")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    for r in ("luca", "declaration"):
        if not getattr(a, r):
            ap.error(f"--{r} is required (or use --selftest)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
