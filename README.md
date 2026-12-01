# Model Distillation for Generalized Standard Materials

<p align="center">
  <a href="https://github.com/Atharvapotnis/model-distillation-gsm/actions/workflows/ci.yml"><img src="https://github.com/Atharvapotnis/model-distillation-gsm/actions/workflows/ci.yml/badge.svg" alt="Continuous integration"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&amp;logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/CUDA-float64-76B900.svg?logo=nvidia&amp;logoColor=white" alt="CUDA float64">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-blue.svg" alt="GPL-3.0 license"></a>
  <a href="https://doi.org/10.5281/zenodo.24712443"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24712443.svg" alt="Zenodo DOI"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#method">Method</a> ·
  <a href="#reproducing-the-paper-workflow">Reproduce the workflow</a> ·
  <a href="#repeated-studies">Repeated studies</a> ·
  <a href="#citation">Citation</a>
</p>

This repository contains the implementation accompanying the paper
*Statistical model distillation for discovery of inelastic constitutive models
with quantified uncertainty*. It supports incompressible elastic (E),
viscoelastic (VE), elastic-viscoplastic (EVP), viscoelastic-elastoplastic (VEEP),
and viscoelastic-viscoplastic (VEVP) benchmark models.

<p align="center">
  <img
    src="assets/figures/model-distillation-gsm-abstract.png"
    alt="Model distillation in response space. Noisy stress measurements determine a target response density. A normalizing flow represents the material parameter density, whose induced response density is matched to the target."
    width="100%"
  >
</p>

<p align="center">
  <em>
    Visualization of model distillation in response space.
    Panel (a) shows the noisy measured stress data <b>d</b><sub>f</sub> and the
    corresponding conditional response density <i>p</i>(<b>f</b> | 𝒟) inferred
    from the data, shown by its mean and uncertainty band. Panel (b) shows a
    schematic representation of the multidimensional material parameter density
    <i>p</i><sub>κ</sub>(<b>κ</b>; <b>θ</b><sub>NF</sub>) through a representative
    two-dimensional projection. In panel (c), propagation of the material
    parameter density through the deterministic parameter-to-response map
    <b>T</b><sub>M</sub> induces the response density
    (<b>T</b><sub>M</sub>)<sub>♯<i>p</i><sub>κ</sub></sub>(<b>f</b>).
    The distance 𝔇 between this induced density and the target response
    density is minimized by updating <b>θ</b><sub>NF</sub>, as indicated by the
    feedback arrow.
  </em>
</p>

## At a glance

| Component | Implementation |
|---|---|
| Measurements | Nine mechanical tests T1–T9 with heteroscedastic observation noise |
| Response inference | One independent exact Gaussian process (GP) per test |
| Model distillation | A normalizing flow (NF) with one Wasserstein-1 critic per test |
| Model reduction | Total-order Sobol' indices and mechanically admissible reduction rules |

## Quick start

### Local CPU installation

Python 3.10 is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/cpu-ci.txt
python -m pip install --no-deps -e .
pytest
```

Pinned dependencies are listed in `requirements/paper.txt` for CUDA and
`requirements/cpu-ci.txt` for CPU testing, with matching versions in
`pyproject.toml`.

### Build the production container

```bash
bash scripts/build_container.sh
```

The container `model_distillation_gsm.sif` is excluded from version control.
An optional first argument sets its output path. For an unprivileged build:

```bash
CONTAINER_BUILD_ARGS=--fakeroot bash scripts/build_container.sh
```

### Run the reference experiment

The supplied Slurm scripts use settings from the authors' cluster: partition
`iam`, QoS `normal`, and GPU type `a100_80gb`. Adjust the partition, QoS, GPU
request, and resource limits for your cluster. The `force_cpus` scheduler
comment is site-specific.

From the repository root, run the CUDA compilation and checkpoint-resume check,
then submit the VEVP benchmark:

```bash
sbatch slurm/run_cuda_smoke.slurm
sbatch slurm/run_vevp_balanced_production.slurm
```

| Goal | Entry point |
|---|---|
| Build and plot a measurement grid | `scripts/build_measurement_dataset.py` |
| Calibrate the model library and construct GP input features | `scripts/build_calibrated_f3.py` |
| Run the complete pipeline | `scripts/run_full_pipeline.py` |
| Run Sobol' sensitivity analysis | `scripts/run_sobol_stage.py` |
| Plot parameter marginals | `scripts/plot_parameter_marginals.py` |
| Evaluate the Maxwell relaxation response | `scripts/analyze_maxwell_fingerprint.py` |

## Method

Each experiment follows six stages:

1. Construct the nine T1–T9 strain histories on integration grids that resolve
   changes in loading.
2. Generate independent heteroscedastic noisy stress observations and select
   the measurement grid using a noise-weighted cubic smoothing spline.
3. Calibrate the complete seven-parameter model library with positive parameters.
   Construct four GP input features: relative time, calibrated stress, stress
   rate, and cumulative absolute stress variation.
4. Fit one zero-mean GP per test using a squared exponential covariance function
   with automatic relevance determination. Optimize its hyperparameters by
   maximizing the log marginal likelihood.
5. Infer the joint material parameter density using an NF. Match the induced and
   target response densities with one Wasserstein-1 critic per test and fresh
   GP posterior samples at each critic and NF update.
6. Average total-order Sobol' indices over physical time within each test, then
   equally across tests. Apply mechanically admissible reduction rules and
   repeat distillation in the reduced parameter space.

T5–T9 are independent ramp-hold tests with ramp durations of 0.05, 0.20, 0.75,
3, and 12 seconds, respectively. The code identifies the four GP input features
as `F3`.

### Measurement grids and GP sampling

Measurement points are concentrated where the fitted spline changes slope
rapidly. A deterministic split uses 70% of the observations for calibration and
GP fitting, and 30% for validation. The GP posterior and distillation use the
complete measurement grid. Fresh posterior function samples preserve temporal
correlation within each test and exclude added observation noise.

## Reproducing the paper workflow

### 1. Measurement grids

```bash
PYTHONPATH=src python scripts/build_measurement_dataset.py \
  --output-dir results/measurement_grid_seed1729 \
  --truth-class VEVP \
  --observation-seed 1729
```

### 2. Deterministic calibration and GP input features

```bash
PYTHONPATH=src python scripts/build_calibrated_f3.py \
  --output-dir results/calibrated_f3_seed1729 \
  --truth-class VEVP \
  --observation-seed 1729 \
  --calibration-seed 1729 \
  --starts 8 \
  --max-nfev 800 \
  --verbose
```

### 3. Full production run

```bash
sbatch slurm/run_vevp_balanced_production.slurm
```

Production settings are defined in
`configs/production/vevp_balanced_reference.yaml`, which references
`configs/measurement_grid/spline_adaptive.yaml`. The run manifest records the
resolved configuration and seeds.

Defaults are float64 CUDA with TorchInductor compilation, 20,000 NF updates,
512 fresh GP posterior samples per update, pointwise response standardization,
equal critic weights, RMSprop for the NF, AdamW for the critics, and checkpoints
every 1,000 updates.

### 4. Sobol' sensitivity analysis

```bash
PYTHONPATH=src python scripts/run_sobol_stage.py \
  --run-dir results/production/<run-name> \
  --output-dir results/production/<run-name>/04_sobol/scalar_ptime_st002_q10q90_N4096 \
  --base-samples 4096 \
  --threshold 0.002
```

### 5. Maxwell relaxation response

Evaluate the small-strain Maxwell relaxation response
$R_{\mathrm{M}}(t)=G+G_{\mathrm{MW}}\exp(-t/g_{\mathrm{MW}})$ at the four T2 hold durations:

```bash
PYTHONPATH=src python scripts/analyze_maxwell_fingerprint.py \
  --run-dir results/production/<run-name>
```

The command reports reference values, sample medians, centered 95% marginal
intervals, and reference value inclusion at 15, 100, 120, and 300 seconds.

## Candidate parameter spaces

| Candidate | Active parameters |
|---|---|
| E | `G` |
| VE | `G`, `G_mw_0`, `g_mw_0` |
| EVP | `G`, `sigma_y`, `H_kin`, `eta_p` |
| VEEP | `G`, `G_mw_0`, `g_mw_0`, `sigma_y`, `H_iso` |
| VEVP | all seven parameters |

Auxiliary deterministic calibration always uses the complete seven-parameter
library. The candidate selection determines the parameters used for distillation
and Sobol' sensitivity analysis.

<details>
<summary><strong>Run an arbitrary parameter subset</strong></summary>

Any nonempty subset of the seven parameters can be specified directly:

```bash
PYTHONPATH=src python scripts/run_full_pipeline.py \
  --output-dir results/custom_G_sigmaY_Hiso \
  --truth-class VEVP \
  --candidate-parameters G,sigma_y,H_iso \
  --device cpu \
  --iterations 100
```

`--candidate-parameters` overrides `--candidate-class`. Omitted parameters take
the mechanically inactive values in `distillation/evaluator.py`. The manifest
records the ordered subset for subsequent sensitivity analysis.

</details>

## Output layout

```text
<run>/
├── 01_measurement_grid/    noisy observations, selected coordinates, and plots
├── 02_calibration_f3/      calibrated library parameters and GP input features
├── 03_distillation/        NF checkpoints, marginals, and response metrics
├── 04_sobol/               pointwise, testwise, and averaged Sobol' indices
└── run_manifest.json       seeds, grids, candidate space, and runtime checks
```

Checkpoints store the NF, critics, optimizer and scheduler states, random-number
generator states, training histories, and parameter samples for reproducible
resumption.

## Repeated studies

Study definitions in `configs/studies/` specify 50 VEVP runs and ten runs each
for E, VE, EVP, and VEEP. Generate their task files without starting computation:

```bash
PYTHONPATH=src python scripts/generate_study_design.py \
  --config configs/studies/vevp_fixedtruth_50seeds.yaml \
  --output-dir results/studies/vevp_fixedtruth_50seeds \
  --workers 4

PYTHONPATH=src python scripts/generate_study_design.py \
  --config configs/studies/model_discovery_4x10.yaml \
  --output-dir results/studies/model_discovery_4x10 \
  --workers 4
```

Submit four concurrent A100 tasks:

```bash
bash slurm/submit_vevp_50seeds.sh
bash slurm/submit_model_discovery_4x10.sh
```

Tasks support resumption and use separate compilation and plotting caches.
Aggregate available results at any time:

```bash
PYTHONPATH=src python scripts/aggregate_study.py \
  --study-dir results/studies/vevp_fixedtruth_50seeds
```

Observation-noise, GP, and NF seeds vary by run. The 40-run study interleaves the
four reference model classes and uses matching seeds for corresponding runs.

Final model reduction combines Sobol' indices with mechanically admissible
reduction rules, limiting behavior, and parameter compensation. The selected
reduced classes are recorded in the study YAML files.

The aggregator reports parameter inclusion, GP and NF response metrics for each
test and across tests, and Maxwell relaxation response coverage at four times.
Response metrics include RMSE, peak absolute reference stress, peak-normalized
RMSE, $R^2$, and centered 95% marginal interval coverage. Across-test summaries
include both weighting by measurement point and equal weighting of tests.

## Repository structure

| Path | Purpose |
|---|---|
| `src/model_distillation_gsm/mechanics/` | Incompressible constitutive solvers |
| `src/model_distillation_gsm/protocols/` | T1–T9 strain histories and integration grids |
| `src/model_distillation_gsm/data/` | Observation noise and measurement-grid selection |
| `src/model_distillation_gsm/calibration/` | Auxiliary deterministic calibration |
| `src/model_distillation_gsm/features/` | GP input feature construction |
| `src/model_distillation_gsm/gp/` | Exact GP fitting and posterior samplers |
| `src/model_distillation_gsm/distillation/` | Normalizing flow, critics, evaluator, and training |
| `src/model_distillation_gsm/workflows/` | Reusable pipeline components |
| `configs/` | Measurement-grid, production, and study configurations |
| `scripts/` | Command-line and plotting entry points |
| `slurm/` | CUDA checks, production jobs, and repeated-study launchers |
| `tests/` | Numerical, data, GP, and checkpoint tests |

## Testing

Run the CPU regression suite with:

```bash
pytest
```

The suite checks constitutive equations, loading histories, measurement grids,
GP input features and posteriors, checkpoints, response metrics, and study
designs. GitHub Actions also validates the launchers and study configurations.

## Citation

If this software contributes to published work, please cite the accompanying
paper and the archived software version used for your results.

**Paper:** A. Potnis, J.-H. Urrea-Quintero, D. Anton, and H. Wessels.
*Statistical model distillation for discovery of inelastic constitutive models
with quantified uncertainty*.

**Software (v1.0.0):**

```bibtex
@misc{potnis_UQInModelDiscoveryGSM_2026,
  author       = {Potnis, Atharva},
  title        = {{UQInModelDiscovery\_GSM}: Statistical Model Distillation for Inelastic Constitutive Model Discovery with Quantified Uncertainty},
  year         = {2026},
  version      = {v1.0.0},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.24712444},
  note         = {Code available from \url{https://github.com/Atharvapotnis/UQInModelDiscovery_GSM.git}},
}
```

The badge above links to the archive across all versions. The citation identifies
v1.0.0 specifically. Machine-readable software metadata and the preferred paper
citation are provided in [`CITATION.cff`](CITATION.cff).

## License

This project is distributed under the [GNU General Public License v3.0](LICENSE).
