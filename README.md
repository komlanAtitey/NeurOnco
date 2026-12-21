# NeurOnco

**Control-guided inference for predefined gene modules, applied to neurotrophic signaling in lung cancer**

[![Python](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-TBD-lightgrey.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.XXXXXXX-blue.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![Version](https://img.shields.io/badge/version-1.0.0-green.svg)](CHANGELOG.md)

[Quickstart](#quickstart) · [Reproduce the manuscript](#reproducing-the-manuscript) · [Validation](#validation-and-benchmarks) · [Limitations](#known-limitations)

</div>

---

NeurOnco answers a question conventional gene-set tests cannot: *was this dataset capable of detecting the effect in the first place?* It evaluates data reliability **before** testing the module of interest, and classifies analyses that fail those checks as **not evaluable** rather than as evidence of absence.

| Component | What it is |
| :-- | :-- |
| [`src/neuronco/`](src/neuronco) | the method, as an importable Python package with a stable API |
| [`pipeline_final/cfp/`](pipeline_final/cfp) | the orchestrator that reproduces every figure and table of the manuscript |

The method is domain-free. The lung-cancer neural-recruitment analysis is its first application, not its scope.

## Contents

- [Why a gate](#why-a-gate)
- [Install](#install)
- [Quickstart](#quickstart)
- [Reproducing the manuscript](#reproducing-the-manuscript)
- [Run of record](#run-of-record)
- [Variance components](#variance-components)
- [Module collections](#module-collections)
- [Validation and benchmarks](#validation-and-benchmarks)
- [Repository layout](#repository-layout)
- [Known limitations](#known-limitations)
- [Data](#data)
- [Citation](#citation)

## Why a gate

A module score in isolation is uninterpretable. In the cohorts analysed here, 36–68% of **all** genes reach *q* < 0.05 under a within-patient paired test, so an arbitrary set of eleven genes also returns a non-zero mean change. Competitive inference against expression-matched comparators removes that background — but it still cannot distinguish *no effect* from *no sensitivity*.

NeurOnco therefore runs three checks alongside every test:

| Gate | Asks | Fails when |
| :-- | :-- | :-- |
| **G₁** positive control | did the assay move something it should have? | `z_pos < 2.0` |
| **G₂** negative control | did it move something it should not have? | `abs(z_neg) > 2.5` |
| **G₃** feasibility | is the estimate supported? | run-declared cut-points |

The first failing gate `j*` sets the verdict: *no biological signal*, *confounded estimate*, or *data and analysis quality*. These license different conclusions and are reported separately.

> [!IMPORTANT]
> **`NOT EVALUABLE` is not `fail-to-reject`.** A withheld estimate is a statement about the data, not about the biology. Do not report a gated-out result as a negative finding.

## Install

> [!IMPORTANT]
> **Python 3.10–3.12.** `spatialdata` sets the floor at 3.10; `numba==0.60.0` and `llvmlite==0.43.0` set the ceiling at 3.12. The pinned set will not resolve on 3.13. Check with `python -V` before you start.

<details open>
<summary><b>Full environment</b> — everything needed to reproduce the manuscript</summary>

<br>

```bash
conda create -n neuronco python=3.12 -y
conda activate neuronco

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Verify, in order — each step tests more than the last:

```bash
python -c "import neuronco; print(neuronco.__version__)"
python -c "import scanpy, squidpy, spatialdata, yaml; print('analysis stack ok')"
python3 -I pipeline_final/cfp/pipeline.py selftest
```

The selftest exercises the orchestrator against stub analyses and needs no data. It must end `ALL SELFTESTS PASS` before you run anything on real cohorts.

</details>

<details>
<summary><b>Method only</b> — the package without the spatial and single-cell stack</summary>

<br>

```bash
python -m pip install -e .
```

Pulls NumPy and SciPy alone. Sufficient for `neuronco.NeurOnco`, the unit tests and the benchmarks. **Not** sufficient for `pipeline_final/cfp/pipeline.py`, which additionally needs PyYAML, Scanpy and Matplotlib, nor for the spatial arm, which needs the full environment above.

</details>

<details>
<summary><b>Running the tests</b></summary>

<br>

`pytest` is a development dependency and is deliberately absent from `requirements.txt`, which records the runtime environment of the run of record:

```bash
python -m pip install pytest
python -m pytest tests/ -q
```

</details>

[`requirements.txt`](requirements.txt) is the exact environment of the run of record — fully pinned, 127 packages, no version ranges. Install it **before** `pip install -e .` so the pins take precedence. [`requirements-lock.txt`](requirements-lock.txt) records the resolved hashes.

## Quickstart

Runs in under a second on synthetic data, no download required:

```bash
python examples/quickstart.py
```

```python
import neuronco as nc

no = nc.NeurOnco(
    n_null=2000,          # surrogate modules forming the null
    obs_draws=1000,       # matched sets per observed estimate
    null_draws=50,        # matched sets per null estimate
    obs_reps=20,          # replications, for Monte Carlo error
    n_bins=25,            # equal-count expression bins
    exclusion="self",     # see "Module collections"
    vif=True,             # inter-gene correlation correction
    seed=20261111,
)

res = no.test(
    diff,                 # genes x donors, within-patient differences
    expr,                 # genes x donors, expression used for binning
    modules,              # dict: name -> list of gene ids
    positive="proliferation",
    negative="olfactory",
)

res.gate.verdict          # "RELEASED" | "NOT EVALUABLE"
res.gate.j_star           # index of the first failing gate, if any
res.table()               # per-module z, p_emp, se_mc, se_total
res.manifest              # inputs, checksums, library versions, seeds
```

If the gate fails, `res.table()` still returns the numbers — but they are marked, and they must not be interpreted. That is the point of the framework.

## Reproducing the manuscript

```bash
#============= 1. Define the inputs (new shell only; skip if still set)

# (1) Scripts, declarations and the pipeline root — code and prespecification
SCRIPT_PATHS=(
  .
  script_NeurOnco/scripts_figure
  script_NeurOnco/scripts_stage2
  script_NeurOnco/scripts_stage2/declarations/spatial_design_v1.json
  script_NeurOnco/scripts_stage2/declarations/dr_design_v1.json
)

# (2) Real datasets — measured data only
DATASET_PATHS=(
  data_NeurOnco/data_bulk
  data_NeurOnco/data_original_luca/46e0287b-9a33-4e83-99f3-8c044131bfdc.h5ad
  data_NeurOnco/data_geo_s7/GSE307534_RAW.tar
  data_NeurOnco/GSE307534_family.soft.gz
)

# Build the --data flags from the path lists (single source of truth)
SCRIPTS=(); for p in "${SCRIPT_PATHS[@]}";  do SCRIPTS+=( --data "$p" );  done
DATASETS=(); for p in "${DATASET_PATHS[@]}"; do DATASETS+=( --data "$p" ); done
DATA=( "${SCRIPTS[@]}" "${DATASETS[@]}" )

echo "scripts:  ${#SCRIPTS[@]}"
echo "datasets: ${#DATASETS[@]}"
echo "total:    ${#DATA[@]}"

#============= 2. Fail early if a real dataset is not staged
missing=0
for p in "${DATASET_PATHS[@]}"; do
  [[ -e "$p" ]] || { echo "MISSING DATASET: $p" >&2; missing=1; }
done
(( missing == 0 )) || { echo "aborting: stage the datasets above first" >&2; return 1 2>/dev/null || exit 1; }

#============= 3. Verify the install
python3 -I pipeline_final/cfp/pipeline.py selftest
python3 -I pipeline_final/cfp/pipeline.py preflight "${DATA[@]}" \
  --out results/cfp_run

#============= 4. Run — this is the one that reaches the stage2 arm
python3 -I pipeline_final/cfp/pipeline.py run "${DATA[@]}" \
  --out results/cfp_run --figures 2,3,4,5,6
```

> [!NOTE]
> `-I` runs Python in isolated mode, so `PYTHONPATH` and user site-packages cannot alter the result. Keep it.

Inputs are classified by what they are, not by flag order: a directory holding `make_supp_figures.py` is the figure scripts, one holding `spatial_organization.py` is the spatial scripts, an `.h5ad` is the atlas, a `.tar` is the Visium archive. A path that does not exist is refused, never guessed.

<details>
<summary><b>Pipeline commands</b></summary>

<br>

| Command | Does |
| :-- | :-- |
| `selftest` | exercises the orchestrator against stub analyses; no data needed |
| `preflight` | validates config, inputs and environment; executes nothing |
| `run` | executes the stage graph; `--force` reruns completed stages |
| `status` | which stages are complete |
| `graph` | the dependency graph |
| `coverage` | **is every manuscript figure and table present?** |
| `freeze` | records the current manifest as the baseline |
| `verify` | compares a run against that baseline |

`run` answers "did the pipeline finish". `coverage` answers the different and more important question: "is the manuscript reproducible from what it produced". A run can complete every stage and still be missing figures, because a skipped, optional or silently partial stage leaves no trace in the stage state.

> [!WARNING]
> Run `coverage` before believing a run. A clean `run` is not evidence that the figures exist.

</details>

<details>
<summary><b>Optional arms drop out cleanly</b></summary>

<br>

With no `.h5ad` configured the single-cell arm is skipped, and with it `depth_asymmetry`, `ischemia` and `module_validation`. With no Visium archive the spatial arm is skipped. Dropped stages are named, never silent, and each names the directory it would have written.

</details>

## Run of record

Every value in the manuscript derives from a single committed run, `stage1_v3_precise`, adopted 2026-11-18.

| Parameter | Value |
| :-- | :-- |
| Null replicates *N* | 2,000 |
| Observed inner draws *D* | 1,000 |
| Null inner draws *D*′ | 50 |
| Observed replications *R* | 20 |
| Permutations | 5,000 |
| Expression bins *B* | 25, equal-count |
| Master seed | 20261111 |
| Cell-matching seed | 20261117 |

Empirical *P* values use the add-one correction, giving a floor of 1/2001 ≈ 5.0 × 10⁻⁴. Values at the floor are reported as such and **never** converted to a normal tail.

Because *D*′ < *D*, the null spread carries more Monte Carlo noise than the observed statistic, which makes the test mildly conservative by construction.

Repeat runs are verified bit-identical. Each emits a manifest recording input fingerprints, matrix checksums in both input and canonical gene order, null-pool membership checksums, retained-gene counts and library versions.

> [!TIP]
> Determinism is reproducibility in the narrow sense and is orthogonal to precision. A fixed seed reproduces a draw exactly without making it accurate — which is why `se_mc` is reported per module alongside the determinism guarantee.

## Variance components

Three standard deviations, answering different questions. They are not interchangeable.

| | Is | Shrinks with *n*? |
| :-- | :-- | :-- |
| `se_pat` | sampling error over patients | yes, as √*n* |
| `se_mc` | Monte Carlo error of the estimator | no — falls as *D*<sup>−1/2</sup> |
| `σ̂₀` | spread over expression-matched gene sets | **no** |

Confidence intervals, meta-analytic weights and heterogeneity use `se_total = sqrt(se_pat² + se_mc²)`. The competitive hypothesis uses `σ̂₀`.

> [!CAUTION]
> Substituting either for the other errs by orders of magnitude, in opposite directions. `σ̂₀` depends on the expression bin rather than the gene, so it takes the same value for every gene in a bin and therefore cannot be the sampling error of any one of them.

## Module collections

The matched null draws surrogate sets from the same expression bins as the module under test. Which genes it may **not** draw is set by `exclusion`:

- `exclusion="self"` — exclude only the module under test. **Use this for collections.**
- `exclusion="collection"` — exclude every module under test. Fine for a handful; wrong beyond roughly fifty.

Excluding every module in a large collection depletes the draw pool, and a depleted pool inflates the error rate:

| Collection size *C* | FDR, self-only | FDR, full exclusion | Pool depth |
| --: | --: | --: | --: |
| 10 | 0.024 | 0.024 | 445 |
| 50 | 0.024 | 0.070 | — |
| 200 | — | 0.561 | 107 |

The package raises a `RuntimeWarning` past `COLLECTION_EXCLUSION_LIMIT = 50`.

## Validation and benchmarks

```bash
python -m pip install pytest      # development dependency, not in requirements.txt
python -m pytest tests/ -q        # 10 tests, ~0.15 s

python benchmarks/gsbench.py      # six estimators, six scenarios
python benchmarks/gate_exp.py     # behaviour when the assay cannot detect
python benchmarks/validate.py     # type-I, power, calibration, robustness
python benchmarks/generalize.py   # collection-level FDR, exclusion scaling
```

Each benchmark writes its result table beside the script and regenerates its figure. The unit tests cover the null construction, the inference step and the gate algebra, and run offline.

### What the benchmarks establish

- [x] **Competitive inference with expression matching is the only configuration calibrated under both failure modes.** Self-contained statistics reject a true null in essentially every replicate under a transcriptome-wide shift *and* under an expression-level confound. CAMERA controls the former, not the latter.
- [x] **Within-module co-expression inflates the competitive statistic** in proportion to mean inter-gene correlation — the failure mode described for correlated gene sets. The variance-inflation correction restores nominal behaviour at **no cost in power**.
- [x] **Calibration holds across twenty configurations** varying sample size, module size, expression regime and background structure. The minimum detectable effect matches the comparators, so the gate withholds estimates without sacrificing sensitivity.
- [x] **The gate converts an undetectable false negative into a declared one.** On cohorts degraded until the positive control fails, four comparators asserted a null on a module carrying a real effect in 35–45% of replicates. NeurOnco returned `NOT EVALUABLE`.
- [x] **Two claims asserted elsewhere in the supplement are now measured:** calibration is insensitive to the bin count *B*, and the test is conservative at low draw counts, as *D*′ < *D* predicts.
- [ ] **Real-cohort comparison on the four bulk cohorts — pre-declared, not yet run.** The protocol and its seven criteria are fixed in [`benchmarks/README.md`](benchmarks/README.md). Everything above is on simulated cohorts with known truth.

> [!NOTE]
> The unchecked box is deliberate. The simulations establish that the estimator behaves correctly where truth is known; they do not establish how it ranks against the alternatives on these specific cohorts. Those are different claims and only one of them has been tested.

Full protocol, result tables and figures: [`docs/validation.md`](docs/validation.md) and Supplementary Information 5, sections 2–4.

## Repository layout

```text
src/neuronco/        api.py  nulls.py  inference.py  gates.py
                     datasets.py  manifest.py
tests/               unit tests
examples/            quickstart.py — runs offline in < 1 s
benchmarks/          gsbench.py  validate.py  generalize.py  gate_exp.py
                     + figure scripts, README.md with the pre-declared protocol
docs/                api.md  validation.md  CODE_SUBMISSION_CHECKLIST.md
pipeline_final/cfp/  pipeline.py  selftest.py  required_outputs.yaml
```

`required_outputs.yaml` declares every manuscript artifact, its producing stage, and — for items no script produces — the reason. `coverage` reads it.

> [!WARNING]
> Items must be `status: generated` or `status: manual`. Anything else falls between the orchestrator and its selftest and will be reported missing forever.

## Known limitations

Stated plainly, because a reviewer who finds these unaided does more damage than one who is told.

<details open>
<summary><b>1. The real-cohort benchmark has not been run</b></summary>

<br>

The comparison against CAMERA, `fry`, GSVA, ssGSEA and `AddModuleScore` on the four bulk cohorts is pre-declared in [`benchmarks/README.md`](benchmarks/README.md) with seven criteria fixed before execution. It has not been executed. Everything reported is on simulated cohorts with known truth.

</details>

<details open>
<summary><b>2. The variance-inflation correction is not yet applied to the reported values</b></summary>

<br>

The squamous estimates and the receptor rejections are pre-correction. The correction is conservative with respect to the primary endpoint — inflation makes a null *harder* to reach — so the adenocarcinoma null is unaffected. The positive findings are correspondingly provisional.

</details>

<details>
<summary><b>3. The framework needs a control pair</b></summary>

<br>

What limits NeurOnco is not the biology of the module but the availability of a positive control the assay should move and a negative control it should not. Where no such pair can be named in advance, the gate has nothing to test and the framework offers no advantage over a conventional competitive test.

</details>

<details>
<summary><b>4. Rejection is relative, not absolute</b></summary>

<br>

Rejection means the module moved **more than comparable sets**, not that it changed in absolute terms. A transcriptome-wide shift shared by the module and its comparators returns a statistic near zero; the framework is blind to such effects by design. This is why a positive control runs alongside every analysis.

</details>

## Data

| Dataset | Source |
| :-- | :-- |
| TCGA-LUAD, TCGA-LUSC | [Genomic Data Commons](https://portal.gdc.cancer.gov) |
| CPTAC-LUAD, CPTAC-LSCC | [CPTAC Data Portal](https://proteomic.datacommons.cancer.gov/pdc) |
| LuCA core release | [project portal](https://luca.i-med.ac.at) · CZI CELLxGENE · Zenodo `10.5281/zenodo.7227571` |
| Spatial (Visium) | GEO [`GSE307534`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE307534) |
| Single-nucleus validation | GEO [`GSE308103`](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE308103) |
| GTEx lung v8 | [GTEx Portal](https://gtexportal.org) |

No dataset is redistributed here. `preflight` reports exactly which cohorts it found and flags any configured cohort with no matching data.

## Citation

```bibtex
@software{neuronco,
  author  = {Atitey, Komlan},
  title   = {NeurOnco: control-guided module testing for paired tumour cohorts},
  version = {1.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.XXXXXXX},
  url     = {https://github.com/[ORG]/neuronco}
}
```

Please cite the accompanying paper as well; see [`CITATION.cff`](CITATION.cff).

## License

`[LICENCE]` — see [`LICENSE`](LICENSE).

> [!CAUTION]
> **Confirm before release.** Work by US federal employees may fall under 17 U.S.C. §105, which places it outside copyright protection in the United States and can make a standard open-source licence inappropriate. Clear this with your institution's technology transfer office before publishing.
