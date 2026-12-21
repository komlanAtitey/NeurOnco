#!/usr/bin/env python3
"""Tested statistical core for the spatial-organization and dimensionality-
reduction analyses.

Everything here obeys the project's non-negotiable: **the donor is the unit of
biological replication.** Spots and cells are measurement units. Every function
that returns a p-value permutes or resamples DONORS, never spots or cells.

The four metrics:

  morans_i                 spatial autocorrelation of a signature within a
                           section -- the quantitative form of "does this
                           signature have coherent spatial organization"
  spatial_signature_test   per-section Moran's I, aggregated to donors, tested
                           by donor-level permutation
  cluster_stability        bootstrap ARI of a clustering, for the resolution
                           ladder
  lisi                     local inverse Simpson's index: iLISI for batch
                           mixing, cLISI for label purity -- the pair that
                           detects over-correction
  neighbour_voting_auroc   MetaNeighbor-style cross-dataset replicability of a
                           cell-type label

Run the tests:   python3 -I spatial_dr_metrics.py --test

The tests use synthetic data with known answers; they do not touch any real
dataset and compute no module score, differential expression or enrichment.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score, roc_auc_score


# --------------------------------------------------------------------------- #
# Spatial weights
# --------------------------------------------------------------------------- #
def knn_weights(coords: np.ndarray, k: int = 6, row_standardise: bool = True
                ) -> sparse.csr_matrix:
    """Symmetric k-nearest-neighbour spatial weights from spot coordinates.

    k = 6 is the natural default for Visium, whose spots sit on a hexagonal
    lattice and therefore have exactly six immediate neighbours. Declare it
    explicitly in the pre-declaration file rather than relying on this default.
    """
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must be (n_spots, 2)")
    n = coords.shape[0]
    if n <= k:
        raise ValueError(f"need more than k={k} spots, got {n}")
    tree = cKDTree(coords)
    # query k+1 because the first hit is the point itself
    _, idx = tree.query(coords, k=k + 1)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)                      # symmetrise
    if row_standardise:
        rs = np.asarray(W.sum(axis=1)).ravel()
        rs[rs == 0] = 1.0
        W = sparse.diags(1.0 / rs) @ W
    return W.tocsr()


def morans_i(x: np.ndarray, W: sparse.csr_matrix) -> float:
    """Moran's I of a signature `x` over the spatial graph `W`.

    I = (n / S0) * (z' W z) / (z' z),  z = x - mean(x), S0 = sum of weights.
    Returns ~0 for spatial noise, >0 for clustered, <0 for checkerboard.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    z = x - x.mean()
    denom = float(z @ z)
    if denom == 0.0:
        return np.nan                        # constant signature: undefined
    s0 = float(W.sum())
    return (n / s0) * float(z @ (W @ z)) / denom


# --------------------------------------------------------------------------- #
# Donor-level inference
# --------------------------------------------------------------------------- #
def spatial_signature_test(per_section_i: dict[str, float],
                           section_to_donor: dict[str, str],
                           n_perm: int = 10000,
                           seed: int = 20261121) -> dict:
    """Is a signature spatially organized, tested at the donor level?

    `per_section_i`   section id -> observed Moran's I
    `section_to_donor` section id -> donor id

    Sections from one donor are averaged FIRST, so a donor contributing three
    sections does not count three times. The test is a one-sample sign-flip
    permutation on the donor-level values: under the null of no spatial
    organization Moran's I is centred near zero and its sign is exchangeable.

    Returns the donor mean, the donor count, and a two-sided empirical p with
    the project's (1 + k) / (1 + n_perm) convention and its resolution floor.
    """
    by_donor: dict[str, list[float]] = {}
    for sec, val in per_section_i.items():
        if np.isnan(val):
            continue
        by_donor.setdefault(section_to_donor[sec], []).append(val)
    donors = sorted(by_donor)
    vals = np.array([np.mean(by_donor[d]) for d in donors])
    n = vals.size
    if n < 3:
        return {"n_donors": n, "mean_i": float(vals.mean()) if n else np.nan,
                "p": np.nan,
                "note": "fewer than 3 donors: not testable at the donor level"}

    rng = np.random.default_rng(seed)
    obs = float(vals.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = (signs * vals).mean(axis=1)
    k = int((np.abs(null) >= abs(obs)).sum())
    return {"n_donors": n,
            "mean_i": obs,
            "sd_i": float(vals.std(ddof=1)),
            "exceedance_count": k,
            "n_perm": n_perm,
            "p": (1.0 + k) / (1.0 + n_perm),
            "at_resolution_floor": k == 0}


def paired_donor_contrast(a: dict[str, float], b: dict[str, float],
                          n_perm: int = 10000, seed: int = 20261121) -> dict:
    """Within-donor paired contrast (e.g. precursor vs invasive), donor-level.

    `a`, `b` map donor id -> value. Only donors present in both contribute.
    Sign-flip permutation on the within-donor differences.
    """
    donors = sorted(set(a) & set(b))
    if len(donors) < 3:
        return {"n_donors": len(donors), "p": np.nan,
                "note": "fewer than 3 paired donors: not testable"}
    d = np.array([b[k] - a[k] for k in donors])
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    null = (rng.choice([-1.0, 1.0], size=(n_perm, d.size)) * d).mean(axis=1)
    k = int((np.abs(null) >= abs(obs)).sum())
    return {"n_donors": len(donors), "mean_diff": obs,
            "sd_diff": float(d.std(ddof=1)),
            "exceedance_count": k, "n_perm": n_perm,
            "p": (1.0 + k) / (1.0 + n_perm), "at_resolution_floor": k == 0}


# --------------------------------------------------------------------------- #
# Clustering robustness
# --------------------------------------------------------------------------- #
def cluster_stability(X: np.ndarray, cluster_fn, n_boot: int = 25,
                      frac: float = 0.8, seed: int = 20261121) -> dict:
    """Bootstrap ARI of a clustering against its own full-data solution.

    `cluster_fn(X) -> labels`. Subsample `frac` of rows, recluster, and compare
    with the reference labels restricted to the same rows. A resolution whose
    mean ARI is low is not a resolution at which a population claim should be
    made -- which is the point of the ladder in A4.
    """
    rng = np.random.default_rng(seed)
    ref = np.asarray(cluster_fn(X))
    n = X.shape[0]
    m = max(2, int(round(frac * n)))
    aris = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=m, replace=False)
        aris.append(adjusted_rand_score(ref[idx], np.asarray(cluster_fn(X[idx]))))
    aris = np.array(aris)
    return {"n_clusters_reference": int(len(np.unique(ref))),
            "mean_ari": float(aris.mean()), "sd_ari": float(aris.std(ddof=1)),
            "min_ari": float(aris.min()), "n_boot": n_boot}


# --------------------------------------------------------------------------- #
# Integration diagnostics
# --------------------------------------------------------------------------- #
def lisi(emb: np.ndarray, labels: np.ndarray, perplexity: int = 30) -> np.ndarray:
    """Local inverse Simpson's index per cell, over `labels`.

    Used two ways, and the pair is what matters:
      iLISI  labels = batch/donor. HIGH is good (batches mixed).
      cLISI  labels = cell type.   LOW is good (types stay pure).
    A correction that raises iLISI while also raising cLISI has removed
    biology, not batch. Reporting one without the other cannot detect that.

    Simple-weight form: the inverse Simpson index of the label distribution
    among each cell's `perplexity` nearest neighbours.
    """
    labels = np.asarray(labels)
    uniq, codes = np.unique(labels, return_inverse=True)
    k = min(perplexity, emb.shape[0] - 1)
    tree = cKDTree(emb)
    _, idx = tree.query(emb, k=k + 1)
    nb = codes[idx[:, 1:]]                                   # drop self
    counts = np.zeros((emb.shape[0], uniq.size))
    for j in range(uniq.size):
        counts[:, j] = (nb == j).sum(axis=1)
    p = counts / k
    return 1.0 / np.sum(p ** 2, axis=1)


def neighbour_voting_auroc(X_ref: np.ndarray, y_ref: np.ndarray,
                           X_qry: np.ndarray, y_qry: np.ndarray) -> dict:
    """MetaNeighbor-style cross-dataset replicability, one AUROC per label.

    Correlation-based neighbour voting: each query cell receives, for each
    reference label, the mean Spearman-style correlation to reference cells
    carrying that label. The AUROC asks whether cells of a label score higher
    for their own label than cells of other labels do.

    AUROC ~0.5 means the population does not replicate across the datasets;
    ~1.0 means it does. This is the right instrument for "are these cell types
    reproducible across samples and technologies", and it needs no shared
    embedding -- only shared genes.
    """
    X_ref_a, X_qry_a = np.asarray(X_ref, float), np.asarray(X_qry, float)
    if X_ref_a.shape == X_qry_a.shape and np.array_equal(X_ref_a, X_qry_a):
        raise ValueError(
            "reference and query are the same matrix: every cell would be its "
            "own nearest reference and vote for its own label, inflating AUROC "
            "toward 1 regardless of whether the label replicates. Pass "
            "independent datasets, or split one dataset by donor first.")

    def rank_rows(M):
        order = M.argsort(axis=1).argsort(axis=1).astype(float)
        return (order - order.mean(axis=1, keepdims=True)) / (
            np.linalg.norm(order - order.mean(axis=1, keepdims=True),
                           axis=1, keepdims=True) + 1e-12)

    R, Q = rank_rows(X_ref_a), rank_rows(X_qry_a)
    S = Q @ R.T                                        # query x ref similarity
    out = {}
    for lab in np.unique(y_ref):
        if lab not in set(np.unique(y_qry)):
            continue
        mask = (np.asarray(y_ref) == lab)
        score = S[:, mask].mean(axis=1)
        truth = (np.asarray(y_qry) == lab).astype(int)
        if truth.sum() == 0 or truth.sum() == truth.size:
            continue
        out[str(lab)] = float(roc_auc_score(truth, score))
    return out


# --------------------------------------------------------------------------- #
# Tests -- synthetic data with known answers
# --------------------------------------------------------------------------- #
def _tests() -> int:
    rng = np.random.default_rng(0)
    fails = []

    def check(name, cond, detail=""):
        print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
        if not cond:
            fails.append(name)

    print("Moran's I")
    # hexagonal-ish lattice
    gx, gy = np.meshgrid(np.arange(30), np.arange(30))
    coords = np.c_[gx.ravel().astype(float), gy.ravel().astype(float)]
    coords[1::2, 0] += 0.5
    W = knn_weights(coords, k=6)
    smooth = coords[:, 0] / 30.0                      # perfect gradient
    noise = rng.normal(size=coords.shape[0])
    check("gradient has high positive I", morans_i(smooth, W) > 0.9,
          f"I={morans_i(smooth, W):.3f}")
    check("white noise has I near 0", abs(morans_i(noise, W)) < 0.1,
          f"I={morans_i(noise, W):.3f}")
    check("constant signature returns nan",
          np.isnan(morans_i(np.ones(coords.shape[0]), W)))
    chk = np.where((gx.ravel() + gy.ravel()) % 2 == 0, 1.0, -1.0)
    check("checkerboard has negative I", morans_i(chk, W) < 0,
          f"I={morans_i(chk, W):.3f}")

    print("\nDonor-level inference")
    secs = {f"s{i}": 0.35 + 0.05 * rng.normal() for i in range(12)}
    s2d = {f"s{i}": f"d{i // 2}" for i in range(12)}      # 2 sections per donor
    r = spatial_signature_test(secs, s2d, n_perm=5000)
    check("6 donors recovered from 12 sections", r["n_donors"] == 6,
          f"n={r['n_donors']}")
    check("consistent positive I is significant", r["p"] < 0.05, f"p={r['p']:.4f}")
    null_secs = {f"s{i}": 0.02 * rng.normal() for i in range(12)}
    rn = spatial_signature_test(null_secs, s2d, n_perm=5000)
    check("centred-at-zero I is not significant", rn["p"] > 0.05, f"p={rn['p']:.4f}")
    r2 = spatial_signature_test({"s0": 0.4, "s1": 0.3},
                                {"s0": "d0", "s1": "d1"}, n_perm=100)
    check("fewer than 3 donors refuses to test", np.isnan(r2["p"]))

    a = {f"d{i}": 1.0 + 0.1 * rng.normal() for i in range(10)}
    b = {k: v - 0.5 for k, v in a.items()}
    rp = paired_donor_contrast(a, b, n_perm=5000)
    check("paired contrast detects a real shift", rp["p"] < 0.01,
          f"p={rp['p']:.4f}, diff={rp['mean_diff']:.3f}")

    print("\nCluster stability")
    from sklearn.cluster import KMeans
    tight = np.vstack([rng.normal(c, 0.25, size=(120, 5))
                       for c in (-6.0, 0.0, 6.0)])
    blob = rng.normal(0, 1.0, size=(360, 5))
    k3 = lambda X: KMeans(3, n_init=5, random_state=0).fit_predict(X)
    st, sb = cluster_stability(tight, k3, n_boot=12), cluster_stability(blob, k3, n_boot=12)
    check("well-separated clusters are stable", st["mean_ari"] > 0.95,
          f"ARI={st['mean_ari']:.3f}")
    check("structureless data is unstable", sb["mean_ari"] < st["mean_ari"],
          f"ARI={sb['mean_ari']:.3f} < {st['mean_ari']:.3f}")

    print("\nLISI")
    n = 300
    emb = rng.normal(size=(2 * n, 2))
    mixed = np.array(["A"] * n + ["B"] * n)
    rng.shuffle(mixed)
    sep = np.vstack([rng.normal(-8, 0.5, size=(n, 2)), rng.normal(8, 0.5, size=(n, 2))])
    sep_lab = np.array(["A"] * n + ["B"] * n)
    check("mixed batches give iLISI near 2", abs(lisi(emb, mixed).mean() - 2.0) < 0.25,
          f"iLISI={lisi(emb, mixed).mean():.3f}")
    check("separated batches give iLISI near 1",
          abs(lisi(sep, sep_lab).mean() - 1.0) < 0.15,
          f"iLISI={lisi(sep, sep_lab).mean():.3f}")

    print("\nNeighbour-voting AUROC")
    ng = 40
    sig = {lab: rng.normal(size=ng) for lab in ("T", "B", "Mac")}
    def make(nper, noise):
        X, y = [], []
        for lab, s in sig.items():
            X.append(s + rng.normal(0, noise, size=(nper, ng)))
            y += [lab] * nper
        return np.vstack(X), np.array(y)
    Xr, yr = make(60, 0.5)
    Xq, yq = make(60, 0.5)
    au = neighbour_voting_auroc(Xr, yr, Xq, yq)
    check("replicating types give AUROC > 0.9", min(au.values()) > 0.9,
          f"min={min(au.values()):.3f}")
    # negative control: two INDEPENDENT structureless datasets, labels random.
    # Nothing replicates, so AUROC must sit at chance.
    lab3 = np.array(["T", "B", "Mac"] * 60)
    Xs1, Xs2 = rng.normal(size=(180, ng)), rng.normal(size=(180, ng))
    ys1, ys2 = rng.permutation(lab3), rng.permutation(lab3)
    aus = neighbour_voting_auroc(Xs1, ys1, Xs2, ys2)
    check("independent noise with random labels gives AUROC near 0.5",
          abs(np.mean(list(aus.values())) - 0.5) < 0.12,
          f"mean={np.mean(list(aus.values())):.3f}")
    # and the leakage guard must fire
    try:
        neighbour_voting_auroc(Xs1, ys1, Xs1, ys1)
        leak_ok = False
    except ValueError:
        leak_ok = True
    check("self-matching reference==query is refused", leak_ok)

    print("\n" + ("ALL TESTS PASS" if not fails else f"{len(fails)} FAILED: {fails}"))
    return 0 if not fails else 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    if ap.parse_args().test:
        raise SystemExit(_tests())
    ap.error("nothing to do; pass --test")
