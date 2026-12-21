#!/usr/bin/env python3
"""R-3: three-way framework comparison for single genes.

    python r3_framework_comparison.py \
        --h5ad data_original_luca/46e0287b-….h5ad \
        --data data/luca_hist --project LuCA-LUAD-all \
        --patient-col donor_id --origin-col origin \
        --require tissue=lung --require "disease=lung adenocarcinoma" \
        --gene ADRB1 --gene ADRB2 \
        --out results/r3_framework

WHAT IT ANSWERS
Do three analytical frameworks with different failure modes agree on the same
quantity? Agreement across them is stronger evidence than any one of them, and
disagreement is itself a reportable result.

  arm (a)  matched pseudobulk — READ FROM the project's existing matrices via
           stage1_histology.load, so it carries the pipeline's own
           median-of-ratios normalization and IS the project's estimate, not a
           reimplementation of it.
  arm (b)  cell-level within-donor regression with library-size and
           detected-gene covariates, inference by weighted donor cluster
           bootstrap. Run on ALL cells, because the claim being tested is that
           cell-level modelling does not need cell-count matching: it never
           sums over unequal numbers of cells. A matched variant is reported
           as a sensitivity.
  arm (c)  donor-level paired analysis of per-donor mean cell values. Exactly
           n-1 degrees of freedom by construction. This is the INFERENTIAL
           ANCHOR for arm (b), not its weaker sibling.

WHY SINGLE GENES AND NOT MODULES
For one gene the project's matched-null construction reduces to comparing that
gene with its own expression bin, which is not the quantity per-gene-result.md
reports. Single genes therefore use normalized expression directly, with no
control-set subtraction, and no new estimand is introduced. The module arm
needs a declared decision about how expression binning works at cell level and
is deliberately NOT in this script.

WHY THE BOOTSTRAP GOVERNS
Residual degrees of freedom computed from cell count are anti-conservative by
orders of magnitude when one donor contributes thousands of cells. Cells from
one donor are not independent biological replicates; the effective sample size
is the number of donors. Where the bootstrap and a Satterthwaite LMM p-value
disagree, THE BOOTSTRAP GOVERNS. Fixed before any result was seen.

MEMORY
Nothing is loaded whole. Raw counts stream from /raw/X in row chunks; only the
target gene columns, the per-cell library size and the per-cell detected-gene
count are retained. The result is cached to .npz so repeated analyses do not
re-stream the atlas.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

try:
    import h5py
except ImportError:
    # Only the streaming path needs h5py. The estimators below are pure
    # numpy/scipy, so they stay importable and unit-testable without it.
    h5py = None

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (p / "exposure_innervation").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

# ---------------------------------------------------------------------------
# FROZEN DECLARATIONS — fixed before the script was run on any real matrix.
# Changing any of them after seeing a result is a deviation and must be logged.
# ---------------------------------------------------------------------------

B_BOOT = 2000       # donor cluster bootstrap replicates. With the +1
                    # correction the smallest attainable two-sided p is
                    # 1/(B+1) ~= 5.0e-4. A p reported AT that floor means
                    # "below the resolution of this bootstrap", never "zero".

# MEASURED CALIBRATION, 2026-11-18, before any real matrix was analysed.
# 300 null replicates per donor count, beta_T = 0, with a donor random
# intercept AND a donor-specific condition offset (no population effect, but
# within-donor contrasts varying donor to donor), 100-1500 cells per donor:
#
#   D   arm (b) bootstrap   arm (c) Wilcoxon   naive CELL-scaled OLS t
#   14       0.077               0.037                  --
#   26       0.063, 0.080        0.057, 0.043          0.807
#   51       0.067               0.050                  --
#
# Two things follow, and they are the empirical reason for the rules below.
#
# 1. CELL-SCALED INFERENCE IS UNUSABLE. A t-test on cell-count degrees of
#    freedom rejects a true null 81% of the time at nominal 5%. This is not a
#    small-sample nuisance; it is the whole reason inference here is
#    donor-scaled. Any MixedLM p printed by this script inherits the same
#    exposure and is reported as a comparator only.
# 2. THE DONOR BOOTSTRAP IS MILDLY ANTI-CONSERVATIVE at these donor counts --
#    about 1.3x to 1.6x nominal -- while arm (c) is calibrated. So arm (c) is
#    the anchor on measurement, not merely on argument, and a bootstrap p
#    between 0.01 and 0.05 with arm (c) null is NOT an established effect.
#    This is the pre-specified fourth concordance row, now with a measured
#    justification rather than an argued one.
BOOT_LIBERAL_FROM = 0.01   # bootstrap p in [BOOT_LIBERAL_FROM, 0.05) is
BOOT_LIBERAL_TO = 0.05     # flagged as within the measured liberality band

CELL_SCALE = 1e4    # per-cell normalization: log1p(count_g / total * CELL_SCALE).
                    # CP10K + log1p, the cell-level convention. It is NOT the
                    # pipeline's median-of-ratios, which is defined on
                    # pseudobulk and has no cell-level analogue. Arm (a) keeps
                    # median-of-ratios; arms (b) and (c) use this. The two arms
                    # therefore measure the same gene on different scales, so
                    # CONCORDANCE IS JUDGED ON SIGN AND ON WHETHER EACH ARM
                    # EXCLUDES ZERO — never by comparing magnitudes across the
                    # (a)/(b) boundary.

MIN_CELLS = 20      # cells per (donor, condition) group, matching the
                    # pseudobulk derivation's --min-cells
MATCH_SEED = 20261117   # for the arm (b)/(c) matched sensitivity variant
CHUNK = 50_000

# Concordance thresholds, from single-cell-expansion-plan.md R-3.
PSEUDO_REP_RATIO = 500   # cells per donor above which an arm (b) significant /
                         # arm (c) null disagreement is read as presumptive
                         # pseudo-replication


def load_stage1():
    """Import stage1_histology so arm (a) uses the pipeline's own loader."""
    here = Path(__file__).resolve().parent
    for cand in (here / "stage1_histology.py",
                 here.parent / "stage1_histology.py",
                 Path("stage1_histology.py")):
        if cand.exists():
            spec = importlib.util.spec_from_file_location("_s1", cand)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


# ---------------------------------------------------------------------------
# h5ad plumbing — same conventions as luca_pseudobulk.py
# ---------------------------------------------------------------------------
def read_obs(path: Path) -> pd.DataFrame:
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    obs = a.obs.copy()
    a.file.close()
    return obs


def matrix_path(f: h5py.File) -> tuple[str, bool]:
    if "raw" in f and "X" in f["raw"]:
        return "raw/X", True
    return "X", False


def var_names(f: h5py.File, raw: bool) -> list[str]:
    grp = f["raw/var"] if raw else f["var"]
    if "feature_name" in grp:
        node = grp["feature_name"]
        if isinstance(node, h5py.Group):
            cats = np.asarray(node["categories"]).astype(str)
            codes = np.asarray(node["codes"])
            return list(cats[codes])
        return [x.decode() if isinstance(x, bytes) else str(x)
                for x in np.asarray(node)]
    idx_key = grp.attrs.get("_index", "_index")
    return [x.decode() if isinstance(x, bytes) else str(x)
            for x in np.asarray(grp[idx_key])]


def stream_cells(path: Path, keep: np.ndarray, gene_idx: np.ndarray,
                 chunk: int = CHUNK):
    """Per-cell values for `gene_idx`, plus library size and detected genes.

    Library size and detected-gene count are computed over the FULL gene set in
    each chunk, not over the target genes — they are nuisance covariates
    describing the cell's capture, so restricting them to two genes would make
    them meaningless.
    """
    if h5py is None:
        sys.exit("streaming needs h5py:  pip install h5py")
    with h5py.File(path, "r") as f:
        xp, is_raw = matrix_path(f)
        X = f[xp]
        enc = X.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode()
        if "csr" not in str(enc).lower():
            raise SystemExit(f"{xp} is '{enc}', not CSR — convert first.")
        n_genes = int(X.attrs["shape"][1])
        indptr = np.asarray(X["indptr"])
        n_cells = len(indptr) - 1
        if n_cells != len(keep):
            raise SystemExit(f"obs has {len(keep)} rows, matrix has {n_cells}")

        vals = np.zeros((int(keep.sum()), len(gene_idx)), dtype=np.float64)
        lib = np.zeros(int(keep.sum()), dtype=np.float64)
        det = np.zeros(int(keep.sum()), dtype=np.int32)
        integral, checked, w = True, False, 0
        for lo in range(0, n_cells, chunk):
            hi = min(lo + chunk, n_cells)
            kc = keep[lo:hi]
            if not kc.any():
                continue
            s, e = int(indptr[lo]), int(indptr[hi])
            if e == s:
                w += int(kc.sum())
                continue
            data = np.asarray(X["data"][s:e], dtype=np.float64)
            cols = np.asarray(X["indices"][s:e])
            ip = indptr[lo:hi + 1] - s
            M = sparse.csr_matrix((data, cols, ip), shape=(hi - lo, n_genes))
            if not checked and data.size:
                sample = data[:5000]
                integral = bool(np.allclose(sample, np.round(sample)))
                checked = True
            Mk = M[kc]
            nk = Mk.shape[0]
            vals[w:w + nk, :] = np.asarray(Mk[:, gene_idx].todense())
            lib[w:w + nk] = np.asarray(Mk.sum(axis=1)).ravel()
            det[w:w + nk] = np.asarray((Mk > 0).sum(axis=1)).ravel()
            w += nk
            print(f"    {hi}/{n_cells} cells scanned", end="\r", flush=True)
        print(f"    {n_cells}/{n_cells} cells scanned")
    if w != vals.shape[0]:
        raise SystemExit(f"wrote {w} of {vals.shape[0]} kept cells — "
                         "chunk accounting error")
    return vals, lib, det, (integral and is_raw)


# ---------------------------------------------------------------------------
# Arm (b): within-donor regression + weighted donor cluster bootstrap
# ---------------------------------------------------------------------------
def donor_sufficient_stats(y, Z, donor_codes, n_donors):
    """Per-donor WITHIN-DONOR demeaned cross-products.

    With a donor intercept for every donor and condition varying within donor,
    the donor effects profile out exactly (Frisch-Waugh-Lovell), leaving

        beta = (sum_i w_i S_i)^-1 (sum_i w_i t_i)

    with S_i = Z_i'Z_i - (Z_i'1)(1'Z_i)/n_i  and
         t_i = Z_i'y_i - (Z_i'1)(sum y_i)/n_i.

    So one pass over the cells yields sufficient statistics for ANY donor
    weighting, and each bootstrap replicate costs a p x p solve rather than a
    refit over millions of rows. The algebra is exact, not an approximation:
    a weighted cluster bootstrap that draws donor i k times is identical to
    weighting donor i by k, because i's cells share one dummy either way.
    """
    p = Z.shape[1]
    S = np.zeros((n_donors, p, p))
    t = np.zeros((n_donors, p))
    n = np.zeros(n_donors)
    for i in range(n_donors):
        m = donor_codes == i
        ni = int(m.sum())
        if ni == 0:
            continue
        Zi, yi = Z[m], y[m]
        zs = Zi.sum(axis=0)
        S[i] = Zi.T @ Zi - np.outer(zs, zs) / ni
        t[i] = Zi.T @ yi - zs * yi.sum() / ni
        n[i] = ni
    return S, t, n


def solve_weighted(S, t, w):
    A = np.tensordot(w, S, axes=(0, 0))
    b = np.tensordot(w, t, axes=(0, 0))
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def arm_b(y, Z, donor_codes, n_donors, rng, b_boot=B_BOOT):
    """Point estimate plus weighted donor cluster bootstrap on coefficient 0."""
    S, t, n = donor_sufficient_stats(y, Z, donor_codes, n_donors)
    beta = solve_weighted(S, t, np.ones(n_donors))
    draws = np.full(b_boot, np.nan)
    for b in range(b_boot):
        w = rng.multinomial(n_donors, np.full(n_donors, 1.0 / n_donors))
        try:
            draws[b] = solve_weighted(S, t, w.astype(float))[0]
        except Exception:
            pass
    d = draws[np.isfinite(draws)]
    if len(d) < b_boot // 2:
        return float(beta[0]), (np.nan, np.nan), np.nan, len(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    # Two-sided bootstrap p with the +1 correction. This is a bootstrap p, not
    # a permutation p: it asks how much of the resampling distribution lies on
    # the far side of zero. Its floor is 1/(B+1).
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    p = min(1.0, (1 + 2 * k) / (len(d) + 1))
    return float(beta[0]), (float(lo), float(hi)), float(p), len(d)


def arm_b_mixedlm(y, Z, donor_codes):
    """Optional Satterthwaite-style comparator. Reported, never decisive."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return None
    try:
        df = pd.DataFrame({"y": y, "T": Z[:, 0], "logL": Z[:, 1],
                           "G": Z[:, 2], "donor": donor_codes})
        m = smf.mixedlm("y ~ T + logL + G", df, groups=df["donor"]).fit()
        return {"beta": float(m.params["T"]), "se": float(m.bse["T"]),
                "p": float(m.pvalues["T"]), "df_resid": float(m.df_resid)}
    except Exception as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
def match_cells(donor_codes, cond, n_donors, seed=MATCH_SEED):
    """Subsample both arms of each donor to the smaller cell count.

    Positional throughout, as in luca_pseudobulk.py: cell position is what the
    matrix rows are addressed by. Note that the drawn SET may differ from the
    pseudobulk derivation's even at the same seed, because an RNG stream
    depends on the sequence of calls made against it. The matched variant is a
    sensitivity analysis, so this does not affect any primary estimate.
    """
    rng = np.random.default_rng(seed)
    keep = np.ones(len(donor_codes), dtype=bool)
    for i in range(n_donors):
        ti = np.flatnonzero((donor_codes == i) & (cond == 1))
        ni = np.flatnonzero((donor_codes == i) & (cond == 0))
        if len(ti) == 0 or len(ni) == 0:
            keep[donor_codes == i] = False
            continue
        n = min(len(ti), len(ni))
        for arr in (ti, ni):
            if len(arr) > n:
                sel = rng.choice(arr, size=n, replace=False)
                drop = np.setdiff1d(arr, sel, assume_unique=False)
                keep[drop] = False
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad", type=Path, required=True)
    ap.add_argument("--data", type=Path, action="append", default=[],
                    help="directory holding the matched pseudobulk matrices "
                         "for arm (a)")
    ap.add_argument("--project", action="append", default=[],
                    help="matched matrix name for arm (a), e.g. LuCA-LUAD-all")
    ap.add_argument("--gene", action="append", required=True)
    ap.add_argument("--patient-col", default="donor_id")
    ap.add_argument("--origin-col", default="origin")
    ap.add_argument("--tumor-pattern", default=r"tumor|tumour|malignant|primary|carcinom|cancer")
    ap.add_argument("--normal-pattern", default=r"normal|adjacent|healthy|non.?malignant|control")
    ap.add_argument("--exclude-pattern", default=r"metasta")
    ap.add_argument("--require", action="append", default=[],
                    metavar="COL=V1,V2")
    ap.add_argument("--celltype-col", default=None)
    ap.add_argument("--celltype", action="append", default=[],
                    help="restrict to these exact cell-type values; repeatable")
    ap.add_argument("--out", type=Path, default=Path("results/r3_framework"))
    ap.add_argument("--cache", type=Path, default=None,
                    help="npz cache of the streamed per-cell values "
                         "(default: <out>/cells.npz)")
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--boot", type=int, default=B_BOOT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.cache or (a.out / "cells.npz")
    rng = np.random.default_rng(a.seed)

    print("=" * 78)
    print("R-3  THREE-WAY FRAMEWORK COMPARISON")
    print("=" * 78)
    print("  (a) matched pseudobulk, read from the project's own matrices")
    print("  (b) cell-level within-donor regression, donor cluster bootstrap")
    print("  (c) donor-level paired analysis  <- inferential anchor")
    print(f"  genes {', '.join(a.gene)} · B = {a.boot} · "
          f"bootstrap p floor = {1 / (a.boot + 1):.1e}")
    print("  Where the bootstrap and the LMM disagree, THE BOOTSTRAP GOVERNS.")

    # ---- cell set ---------------------------------------------------------
    spec = {"h5ad": a.h5ad.name, "require": sorted(a.require),
            "celltype_col": a.celltype_col, "celltype": sorted(a.celltype),
            "genes": list(a.gene), "patient": a.patient_col,
            "origin": a.origin_col, "exclude": a.exclude_pattern}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if json.loads(str(z["spec"])) == spec:
            print(f"\n  reusing cache {cache} "
                  f"({int(z['vals'].shape[0]):,} cells)")
            vals, lib, det = z["vals"], z["lib"], z["det"]
            donor_codes, cond = z["donor_codes"], z["cond"]
            donors = [str(x) for x in z["donors"]]
        else:
            print(f"\n  cache {cache} was built for a different cell set; "
                  "re-streaming")
            cache.unlink()
    if not cache.exists():
        print(f"\n  reading obs from {a.h5ad.name}")
        obs = read_obs(a.h5ad)
        for c in (a.patient_col, a.origin_col):
            if c not in obs.columns:
                sys.exit(f"'{c}' not in obs")

        keep_mask = pd.Series(True, index=obs.index)
        for s in a.require:
            if "=" not in s:
                sys.exit(f"--require needs COL=VALUE, got '{s}'")
            col, v = s.split("=", 1)
            if col not in obs.columns:
                sys.exit(f"--require column '{col}' not in obs")
            allowed = {x.strip().lower() for x in v.split(",")}
            m = obs[col].astype(str).str.lower().isin(allowed)
            print(f"    require {col} in {sorted(allowed)}: "
                  f"keeps {int(m.sum()):,}")
            keep_mask &= m

        o = obs[a.origin_col].astype(str).str.lower()
        c = pd.Series(pd.NA, index=obs.index, dtype="object")
        c[o.str.contains(a.normal_pattern, regex=True, na=False)] = "normal"
        c[o.str.contains(a.tumor_pattern, regex=True, na=False)] = "tumor"
        both = (o.str.contains(a.tumor_pattern, na=False)
                & o.str.contains(a.normal_pattern, na=False))
        c[both] = "normal"          # "normal adjacent to tumor" is NORMAL
        if a.exclude_pattern:
            c[o.str.contains(a.exclude_pattern, regex=True, na=False)] = pd.NA
        c[~keep_mask] = pd.NA

        if a.celltype_col:
            if a.celltype_col not in obs.columns:
                sys.exit(f"'{a.celltype_col}' not in obs")
            if a.celltype:
                ct = obs[a.celltype_col].astype(str)
                c[~ct.isin(a.celltype)] = pd.NA
                print(f"    cell types {a.celltype}: "
                      f"keeps {int(c.notna().sum()):,}")

        # --min-cells on (donor, condition), as the pseudobulk derivation does
        key = (obs[a.patient_col].astype(str) + "|" + c.astype(str)).where(
            c.notna())
        sizes = key.value_counts()
        ok = set(sizes[sizes >= MIN_CELLS].index)
        c[~key.isin(ok)] = pd.NA

        keep = c.notna().to_numpy()
        print(f"    {int(keep.sum()):,} cells in "
              f"{len(set(key[c.notna()]))} (donor, condition) groups "
              f"clearing --min-cells {MIN_CELLS}")

        with h5py.File(a.h5ad, "r") as f:
            _, is_raw = matrix_path(f)
            genes = var_names(f, is_raw)
        order = {}
        for i, g in enumerate(genes):
            order.setdefault(g, i)
        missing = [g for g in a.gene if g not in order]
        if missing:
            sys.exit(f"genes absent from the matrix: {missing}")
        gene_idx = np.array([order[g] for g in a.gene])

        print("  streaming per-cell values")
        vals, lib, det, is_counts = stream_cells(a.h5ad, keep, gene_idx)
        if not is_counts:
            print("  WARNING: matrix does not look like raw integer counts")

        dser = obs[a.patient_col].astype(str)[keep]
        donors = sorted(dser.unique())
        dmap = {d: i for i, d in enumerate(donors)}
        donor_codes = dser.map(dmap).to_numpy(dtype=np.int32)
        cond = (c[keep].astype(str) == "tumor").to_numpy().astype(np.int8)
        np.savez_compressed(cache, vals=vals, lib=lib, det=det,
                            donor_codes=donor_codes, cond=cond,
                            donors=np.array(donors, dtype=object),
                            spec=json.dumps(spec))
        print(f"  cached to {cache}")

    n_donors = len(donors)
    paired = np.array([
        ((donor_codes == i) & (cond == 1)).any()
        and ((donor_codes == i) & (cond == 0)).any()
        for i in range(n_donors)])
    print(f"\n  {len(cond):,} cells · {n_donors} donors · "
          f"{int(paired.sum())} with both arms")

    # Donors contributing only one arm cannot inform a within-donor contrast
    # and are dropped: their cells would add only to the nuisance covariates.
    keep_d = paired[donor_codes]
    vals, lib, det = vals[keep_d], lib[keep_d], det[keep_d]
    donor_codes, cond = donor_codes[keep_d], cond[keep_d]
    remap = {old: new for new, old in enumerate(np.flatnonzero(paired))}
    donor_codes = np.array([remap[int(x)] for x in donor_codes],
                           dtype=np.int32)
    donors = [donors[i] for i in np.flatnonzero(paired)]
    n_donors = len(donors)
    cpd = len(cond) / max(n_donors, 1)
    print(f"  after dropping unpaired donors: {len(cond):,} cells, "
          f"{n_donors} donors, {cpd:,.0f} cells/donor")

    s1 = load_stage1()
    if s1 is None:
        print("\n  stage1_histology.py not found — arm (a) will be SKIPPED. "
              "Run from the\n  directory holding it so arm (a) uses the "
              "pipeline's own normalization.")

    rows = []
    for gi, g in enumerate(a.gene):
        print(f"\n{'-' * 78}\n[{g}]\n{'-' * 78}")
        raw = vals[:, gi]
        y = np.log1p(raw / np.maximum(lib, 1.0) * CELL_SCALE)
        frac = float((raw > 0).mean())
        nz = int((raw > 0).sum())
        print(f"  detection: nonzero in {frac:.2%} of cells "
              f"({nz:,} of {len(raw):,})")
        # A gene detected in a small minority of cells is not thereby
        # unusable, but the pooled cell-level coefficient is then dominated by
        # zeros and an OLS mean difference is a weak description of it. The
        # 50%-of-SAMPLES bar used in R-4 was a pseudobulk criterion and does
        # not transfer to cells, so no gate is applied here — the figure is
        # printed so the estimate is read with it in view, and the hurdle
        # decomposition (expressing fraction vs level among expressors) is the
        # analysis that resolves it.
        if frac < 0.05:
            print(f"    CAUTION: under 5% of cells carry {g}. The pooled "
                  "coefficient is mostly a\n    statement about how often it "
                  "is detected, not about its level where expressed.")

        Z = np.column_stack([cond.astype(float),
                             np.log(np.maximum(lib, 1.0)),
                             det.astype(float)])

        # ---- arm (b), all cells ------------------------------------------
        bb, bci, bp, nb = arm_b(y, Z, donor_codes, n_donors, rng, a.boot)
        print(f"  arm (b) all cells   beta = {bb:+.5f}  "
              f"95% CI [{bci[0]:+.5f}, {bci[1]:+.5f}]  "
              f"bootstrap p = {bp:.4g}  ({nb} usable draws)")
        lmm = arm_b_mixedlm(y, Z, donor_codes)
        if lmm is None:
            print("    (statsmodels absent — the Satterthwaite comparator is "
                  "unavailable;\n     the bootstrap is the declared primary "
                  "inference, so nothing is lost)")
        elif "error" in lmm:
            print(f"    (MixedLM failed: {lmm['error']})")
        else:
            print(f"    MixedLM comparator  beta = {lmm['beta']:+.5f}  "
                  f"p = {lmm['p']:.4g}  (df_resid = {lmm['df_resid']:.0f}, "
                  "cell-scaled — NOT decisive)")

        # ---- arm (b), matched sensitivity ---------------------------------
        mk = match_cells(donor_codes, cond, n_donors)
        mb, mci, mp, _ = arm_b(y[mk], Z[mk], donor_codes[mk], n_donors, rng,
                               a.boot)
        print(f"  arm (b) matched     beta = {mb:+.5f}  "
              f"95% CI [{mci[0]:+.5f}, {mci[1]:+.5f}]  "
              f"bootstrap p = {mp:.4g}  ({mk.sum():,} of {len(mk):,} cells)")

        # ---- arm (c) ------------------------------------------------------
        dt = np.array([y[(donor_codes == i) & (cond == 1)].mean()
                       for i in range(n_donors)])
        dn = np.array([y[(donor_codes == i) & (cond == 0)].mean()
                       for i in range(n_donors)])
        d = dt - dn
        cm = float(d.mean())
        cse = float(d.std(ddof=1) / np.sqrt(len(d)))
        tci = stats.t.interval(0.95, len(d) - 1, loc=cm, scale=cse)
        wp = (float(stats.wilcoxon(dt, dn).pvalue)
              if not np.allclose(d, 0) else np.nan)
        tp = float(stats.ttest_rel(dt, dn).pvalue)
        print(f"  arm (c) donor-level mean delta = {cm:+.5f}  "
              f"95% CI [{tci[0]:+.5f}, {tci[1]:+.5f}]  "
              f"Wilcoxon p = {wp:.4g}  paired t p = {tp:.4g}  (n = {len(d)})")

        # ---- arm (a) ------------------------------------------------------
        a_est = a_ci = a_p = None
        for proj in a.project:
            root = next((r for r in a.data
                         if (r / f"{proj}.counts.tsv.gz").exists()), None)
            # The two causes are reported separately. An earlier version
            # printed "matrix not found" for both, which sent a diagnosis down
            # the wrong path.
            if s1 is None:
                print(f"  arm (a) {proj}: SKIPPED — stage1_histology.py was "
                      "not importable")
                continue
            if root is None:
                looked = ", ".join(str(r / f"{proj}.counts.tsv.gz")
                                   for r in a.data) or "(no --data given)"
                print(f"  arm (a) {proj}: SKIPPED — counts matrix not found. "
                      f"Looked for: {looked}")
                continue
            got = s1.load(proj, root, gene_order="name")
            if got is None:
                print(f"  arm (a) {proj}: could not load; skipped")
                continue
            X, pg, meta = got
            pos = {gg: i for i, gg in enumerate(pg)}
            if g not in pos:
                print(f"  arm (a) {proj}: {g} NOT IN the pseudobulk matrix "
                      "-> NOT EVALUABLE in this arm")
                continue
            ti, ni, pids = s1.paired_index(meta)
            col = X[:, pos[g]]
            pd_ = col[ti] - col[ni]
            a_est = float(pd_.mean())
            ase = float(pd_.std(ddof=1) / np.sqrt(len(pd_)))
            a_ci = stats.t.interval(0.95, len(pd_) - 1, loc=a_est, scale=ase)
            awp = (float(stats.wilcoxon(col[ti], col[ni]).pvalue)
                   if not np.allclose(pd_, 0) else np.nan)
            a_p = awp
            print(f"  arm (a) {proj:22s} mean delta = {a_est:+.5f}  "
                  f"95% CI [{a_ci[0]:+.5f}, {a_ci[1]:+.5f}]  "
                  f"Wilcoxon p = {awp:.4g}  (n = {len(pd_)} pairs)")

        # ---- concordance --------------------------------------------------
        # Magnitudes are NOT compared across the (a)/(b) boundary: arm (a) is
        # median-of-ratios pseudobulk, arms (b)/(c) are log1p-CP10K cell
        # values. Sign agreement and whether each interval excludes zero are
        # the comparable quantities.
        signs = {"a": np.sign(a_est) if a_est is not None else np.nan,
                 "b": np.sign(bb), "c": np.sign(cm)}
        have = [v for v in signs.values() if np.isfinite(v) and v != 0]
        same = len(set(have)) == 1 and len(have) >= 2
        b_sig = np.isfinite(bp) and bp < 0.05
        c_sig = np.isfinite(wp) and wp < 0.05
        a_sig = a_p is not None and np.isfinite(a_p) and a_p < 0.05
        b_marginal = (np.isfinite(bp)
                      and BOOT_LIBERAL_FROM <= bp < BOOT_LIBERAL_TO)
        if b_marginal:
            print(f"  NOTE: arm (b) bootstrap p = {bp:.4g} falls in the band "
                  "where this bootstrap was\n        measured to run ~1.3-1.6x "
                  "nominal. Not decisive on its own; arm (c) governs.")
        if not same:
            verdict = ("SIGNS DISAGREE — framework-dependent. NOT reported as "
                       "a finding; the disagreement is the result.")
        elif b_sig and not c_sig and cpd >= PSEUDO_REP_RATIO:
            verdict = (f"PRESUMPTIVE PSEUDO-REPLICATION — arm (b) significant, "
                       f"arm (c) null at {cpd:,.0f} cells/donor. Arm (c) "
                       "governs; arm (b) is unsupported by donor-scaled "
                       "inference.")
        elif same and b_sig and c_sig and a_sig:
            verdict = ("CONCORDANT — same sign in every arm, and all three "
                       "arms exclude zero.")
        elif same and b_sig and c_sig and a_est is not None and not a_sig:
            # DEFECT FIXED 2026-11-18, found in the first real run: the verdict
            # checked only the two donor-scaled arms and would call ADRB1
            # "CONCORDANT" while arm (a) -- the project's OWN pseudobulk
            # estimate -- spanned zero (95% CI [-0.177, +0.001], p = 0.063).
            # Reporting agreement between two arms while silently dropping the
            # third from the test is exactly the kind of selective reading this
            # comparison exists to prevent.
            verdict = ("DONOR-SCALED ARMS ONLY — arms (b) and (c) exclude "
                       "zero and agree in sign, but arm (a), the project's own "
                       "matched pseudobulk estimate, does NOT. Report all "
                       "three; the cell-level arms are not a substitute for "
                       "the pseudobulk arm being null.")
        elif same and b_marginal and not c_sig:
            verdict = ("NOT ESTABLISHED — arm (b) only marginally excludes "
                       "zero, inside the measured liberality band, and arm "
                       "(c) does not. Direction recorded, effect not claimed.")
        elif same:
            verdict = ("DIRECTION ROBUST, significance not established in "
                       "every arm. The direction is the finding; no single "
                       "magnitude is the estimate.")
        else:
            verdict = "indeterminate"
        print(f"\n  VERDICT: {verdict}")

        rows.append({
            "gene": g, "n_cells": int(len(cond)), "n_donors": n_donors,
            "cells_per_donor": cpd, "frac_cells_nonzero": frac,
            "arm_a_delta": a_est,
            "arm_a_ci_lo": a_ci[0] if a_ci else np.nan,
            "arm_a_ci_hi": a_ci[1] if a_ci else np.nan,
            "arm_b_beta": bb, "arm_b_ci_lo": bci[0], "arm_b_ci_hi": bci[1],
            "arm_b_boot_p": bp,
            "arm_b_matched_beta": mb, "arm_b_matched_boot_p": mp,
            "arm_b_lmm_beta": (lmm or {}).get("beta", np.nan),
            "arm_b_lmm_p": (lmm or {}).get("p", np.nan),
            "arm_c_delta": cm, "arm_c_ci_lo": tci[0], "arm_c_ci_hi": tci[1],
            "arm_c_wilcoxon_p": wp, "arm_c_ttest_p": tp,
            "arm_a_wilcoxon_p": a_p if a_p is not None else np.nan,
            "detection_frequency_contrast": bool(frac < 0.05),
            "verdict": verdict,
        })

    out = pd.DataFrame(rows)
    out.to_csv(a.out / "framework_comparison.csv", index=False)
    print(f"\n{'=' * 78}")
    print("READING (criteria fixed before the numbers were seen)")
    print("=" * 78)
    print("  Arm (c) is the anchor: n-1 degrees of freedom, no distributional")
    print("  assumption beyond the paired test. Arm (b) adds power and")
    print("  covariate control but its cell-scaled degrees of freedom are not")
    print("  the effective sample size. Arm (a) is the project's own estimate.")
    print("  Magnitudes are comparable WITHIN the (b)/(c) pair only.")
    print(f"\nwrote {a.out}/framework_comparison.csv")


if __name__ == "__main__":
    main()
