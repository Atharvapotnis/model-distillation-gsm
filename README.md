# Model Distillation for Generalized Standard Materials

<p align="center">
  <a href="https://github.com/Atharvapotnis/model-distillation-gsm/actions/workflows/ci.yml"><img src="https://github.com/Atharvapotnis/model-distillation-gsm/actions/workflows/ci.yml/badge.svg" alt="Continuous integration"></a>
  <img src="https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&amp;logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/CUDA-float64-76B900.svg?logo=nvidia&amp;logoColor=white" alt="CUDA float64">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0-blue.svg" alt="GPL-3.0 license"></a>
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
viscoelastic (VE), elastoviscoplastic (EVP), viscoelasto-plastic (VEEP), and
viscoelastoviscoplastic (VEVP) material models.

<p align="center">
  <img
    src="assets/figures/model-distillation-gsm-abstract.png"
    alt="Schematic of model distillation in response space. Measurements inform a target stress-response density, while material-parameter samples are propagated through the deterministic constitutive model to form an induced response density that is matched to the target."
    width="100%"
  >
</p>

<p align="center">
  <em>
    Visualization of model distillation in response space. For illustration,
    one representative stress component is shown as the step response of a
    non-oscillatory damped system with a single peak and monotonic setting.
    Panel (a) shows the noisy measured stress data <b>d</b><sub>f</sub> and the
    corresponding conditional response density <i>p</i>(<b>f</b> | 𝒟) inferred
    from the data, shown by its mean and uncertainty band. Panel (b) shows a
    schematic representation of the multidimensional material parameter density
    <i>p</i><sub>κ</sub>(<b>κ</b>; <b>θ</b><sub>NF</sub>) through a representative
    two-dimensional projection. In panel (c), propagation of the material
    parameter density through the deterministic parameter-to-response map
    <b>T</b><sub>M</sub> induces the response density
    (<b>T</b><sub>M</sub>)<sub>♯<i>p</i><sub>κ</sub></sub>(<b>f</b>).
    The discrepancy 𝔇 between this induced density and the target response
    density is minimized by updating <b>θ</b><sub>NF</sub>, as indicated by the
    feedback arrow.
  </em>
</p>

## At a glance

| Component | Implementation |
|---|---|
| Constitutive library | E, VE, EVP, VEEP, and VEVP generalized standard materials |
| Measurements | Nine T1--T9 test curves with heteroscedastic noise |
| Grid selection | Spline-based, gradient-zone adaptive measurement grids |
| Mechanics features | Positive full-VEVP calibration and four F3 coordinates |
| Response uncertainty | Nine independent exact ARD-RBF Gaussian processes |
| Model distillation | Normalizing flow with one Wasserstein critic per curve |
| Model reduction | Physical-time and equal-curve aggregated total-order Sobol indices |
| Production environment | Python 3.10, float64 CUDA, TorchInductor, and Slurm |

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

Exact direct dependency versions are recorded in `requirements/paper.txt` for
the CUDA container and `requirements/cpu-ci.txt` for CPU continuous
integration. `pyproject.toml` uses the same pinned versions.

### Build the production container

```bash
bash scripts/build_container.sh
```

This creates `model_distillation_gsm.sif`, which is intentionally excluded
from version control. Pass a different output path as the first argument when
needed. On systems requiring an unprivileged build, use:

```bash
CONTAINER_BUILD_ARGS=--fakeroot bash scripts/build_container.sh
```

### Run the reference experiment

From the repository root, first run the CUDA compilation and checkpoint-resume
smoke test, then submit the balanced-reference VEVP experiment:

```bash
sbatch slurm/run_cuda_smoke.slurm
sbatch slurm/run_vevp_balanced_production.slurm
```

| Goal | Entry point |
|---|---|
| Build and plot a measurement grid | `scripts/build_measurement_dataset.py` |
| Calibrate VEVP and construct F3 features | `scripts/build_calibrated_f3.py` |
| Run the complete pipeline | `scripts/run_full_pipeline.py` |
| Run Sobol analysis | `scripts/run_sobol_stage.py` |
| Plot parameter marginals | `scripts/plot_parameter_marginals.py` |
| Analyze the Maxwell fingerprint | `scripts/analyze_maxwell_fingerprint.py` |

## Method

Each experiment follows six stages:

1. Construct the nine T1--T9 strain histories on event-aware integration grids.
2. Generate independent heteroscedastic noisy stress observations and select
   the measurement grid with the spline-based gradient-zone method.
3. Calibrate a positive full-VEVP model and extract the four F3 coordinates.
4. Fit nine independent zero-mean exact ARD-RBF Gaussian processes by
   marginal-likelihood point estimation.
5. Distil fresh correlated latent GP paths into a parameter distribution with
   a normalizing flow and one critic per protocol curve.
6. Rank parameters using total-order Sobol indices aggregated first over
   physical time and then equally across curves.

The paper labels the individual tests T1--T9. T5--T9 are the five independent
ramp-hold tests with ramp durations of 0.05, 0.20, 0.75, 3, and 12 seconds,
respectively. In the code and output files, these retain their existing
`T5_virgin_R1_*` through `T5_virgin_R5_*` keys; T1--T4 keep the same labels.

### Measurement-grid contract

A noise-weighted cubic smoothing spline supplies the gradient-change score.
Low-, medium-, and high-gradient regions then receive duration- and score-aware
sampling densities. The final number of measurement points is data dependent.

The selected coordinates are partitioned deterministically by gradient zone:

- 70% condition the deterministic calibration and GP likelihood;
- 30% provide GP held-out diagnostics;
- 100% form the GP posterior query grid and NF target grid.

### Online latent GP sampling

Observation noise enters GP fitting but is not added to posterior function
paths. The nine fitted GP models remain in memory, and every NF iteration draws
a fresh correlated batch directly from their latent posteriors.

## Reproducing the paper workflow

### 1. Measurement grids

```bash
PYTHONPATH=src python scripts/build_measurement_dataset.py \
  --output-dir results/measurement_grid_seed1729 \
  --truth-class VEVP \
  --observation-seed 1729
```

### 2. Deterministic calibration and F3 coordinates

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

The launcher passes `configs/production/vevp_balanced_reference.yaml` to the
pipeline; that file references
`configs/measurement_grid/spline_adaptive.yaml`. Both YAML files are
authoritative executable configurations. Resolved paths and effective seeds
are written to `run_manifest.json`.

Production defaults are float64 CUDA, strict TorchInductor compilation, 20,000
NF iterations, 512 fresh GP paths per iteration, pointwise measurement
normalization, equal weighting of the nine critics, RMSprop for the NF, AdamW
for the critics, and checkpoints every 1,000 iterations.

The final NF map defaults to `exp(z)` for every active parameter. The checked-in
production and study YAML files also set `reciprocal_parameters: false`.
`--reciprocal-parameters` explicitly enables `exp(-z)` for yield stress `sigma_y`
and Maxwell relaxation time `g_mw_0`, including when overriding a YAML file.
`--no-reciprocal-parameters` explicitly disables it. The same choice is available
through `distillation.reciprocal_parameters` in production and study YAML files.
Both settings keep the physical parameters positive.
The setting is recorded in the effective run configuration and checkpoint
configuration. Existing checkpoints without this field use the original
reciprocal map; resuming with a different setting is rejected. Use a new
output directory (and a new `RUN_TAG` for the production Slurm launcher) when
comparing the two settings.

To submit a VEVP experiment with the reciprocal map disabled using the existing
Slurm launcher, run from the repository root:

```bash
sbatch --export=ALL,TRUTH_CLASS=VEVP,CANDIDATE_CLASS=VEVP,RECIPROCAL_PARAMETERS=false,RUN_TAG=vevp_reciprocal_off_seed1729 \
  slurm/run_vevp_balanced_production.slurm
```

The override applies to both `sigma_y` and `g_mw_0`. An unset
`RECIPROCAL_PARAMETERS` uses the YAML setting. Use a distinct `RUN_TAG` for each
experiment; the launcher automatically resumes checkpoints under that tag.

### 4. Sobol analysis

```bash
PYTHONPATH=src python scripts/run_sobol_stage.py \
  --run-dir results/production/<run-name> \
  --output-dir results/production/<run-name>/04_sobol/scalar_ptime_st002_q10q90_N4096 \
  --base-samples 4096 \
  --threshold 0.002
```

### 5. Maxwell relaxation fingerprint

Evaluate the one-branch Maxwell fingerprint
$R(t)=G+G_1\exp(-t/g_1)$ at the four T2 hold durations:

```bash
PYTHONPATH=src python scripts/analyze_maxwell_fingerprint.py \
  --run-dir results/production/<run-name>
```

The command writes truth values, posterior medians, 95% intervals, and truth
inclusion at 15, 100, 120, and 300 seconds.

## Candidate parameter spaces

| Candidate | Active parameters |
|---|---|
| E | `G` |
| VE | `G`, `G_mw_0`, `g_mw_0` |
| EVP | `G`, `sigma_y`, `H_kin`, `eta_p` |
| VEEP | `G`, `G_mw_0`, `g_mw_0`, `sigma_y`, `H_iso` |
| VEVP | all seven parameters |
| VEVP_NO_ETA | full VEVP without `eta_p` |

The deterministic F3 stage always calibrates the full positive VEVP model.
The candidate selection controls the parameter space distilled by the NF and
subsequently analyzed by Sobol.

<details>
<summary><strong>Run an arbitrary parameter subset</strong></summary>

Any nonempty subset of the seven full-VEVP parameters can be used without
defining a new named class:

```bash
PYTHONPATH=src python scripts/run_full_pipeline.py \
  --output-dir results/custom_G_sigmaY_Hiso \
  --truth-class VEVP \
  --candidate-parameters G,sigma_y,H_iso \
  --device cpu \
  --iterations 100
```

`--candidate-parameters` overrides `--candidate-class`. Unlisted mechanisms
are embedded using the mechanically inactive defaults in
`distillation/evaluator.py`. The ordered subset is stored in the run manifest
and reused by Sobol postprocessing.

</details>

## Output layout

```text
<run>/
├── 01_measurement_grid/    noisy observations, selected coordinates, and plots
├── 02_calibration_f3/      calibrated VEVP parameters and F3 arrays
├── 03_distillation/        NF checkpoints, marginals, and response metrics
├── 04_sobol/               pathwise, curvewise, and aggregate Sobol results
└── run_manifest.json       seeds, grids, candidate space, and runtime checks
```

Every checkpoint stores the flow, critics, optimizers, schedulers, RNG states,
training histories, and an independent parameter sample. Interrupted runs can
therefore resume from the latest complete checkpoint.

## Repeated studies

Study definitions are in `configs/studies/`. Generate a deterministic task
design without starting computation:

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

Submit four concurrent, cache-isolated A100 tasks:

```bash
bash slurm/submit_vevp_50seeds.sh
bash slurm/submit_model_discovery_4x10.sh
```

Each task is resumable and owns independent TorchInductor, Triton, CUDA,
driver-link, and Matplotlib cache directories. Aggregate completed and
incomplete tasks at any time:

```bash
PYTHONPATH=src python scripts/aggregate_study.py \
  --study-dir results/studies/vevp_fixedtruth_50seeds
```

Across trials, observation, GP, and NF seeds advance with the trial index. In
the 4x10 design, truth classes are interleaved so each four-task wave uses the
same paired trial seeds.

Sobol analysis supplies quantitative screening evidence; it is not an
automatic model-class classifier. The final reduced class is a human,
mechanics-informed decision based on grouped constitutive mechanisms, limiting
behavior, parameter compensation, and Sobol results. These decisions are
recorded in the study YAML files.

The study aggregator reports trial-level parameter inclusion; curvewise,
complete-grid point-weighted, and equal-curve GP/NF response metrics; and the
four-time Maxwell-fingerprint coverage. Response metrics include raw RMSE,
true peak stress, peak-normalized RMSE, $R^2$, and 95% coverage.

## Repository structure

| Path | Purpose |
|---|---|
| `src/model_distillation_gsm/mechanics/` | Incompressible constitutive solvers |
| `src/model_distillation_gsm/protocols/` | T1--T9 strain histories and integration grids |
| `src/model_distillation_gsm/data/` | Observation noise and measurement-grid selection |
| `src/model_distillation_gsm/calibration/` | Positive full-VEVP deterministic calibration |
| `src/model_distillation_gsm/features/` | F3 feature construction |
| `src/model_distillation_gsm/gp/` | Exact GP fitting and posterior samplers |
| `src/model_distillation_gsm/distillation/` | Normalizing flow, critics, evaluator, and training |
| `src/model_distillation_gsm/workflows/` | Reusable pipeline components |
| `configs/` | Authoritative measurement, production, and study configurations |
| `scripts/` | Command-line and plotting entry points |
| `slurm/` | Isolated CUDA smoke, production, and study launchers |
| `tests/` | Numerical, data-contract, GP, and checkpoint tests |

## Testing

Run the CPU regression suite with:

```bash
pytest
```

The suite covers constitutive equations, protocol construction, data
contracts, F3 features, GP posterior contracts, distillation checkpoints,
response metrics, Maxwell fingerprints, and repeated-study design. GitHub
Actions executes the pinned CPU suite and validates the launchers and study
designs on every push.

## Citation

If this software contributes to published work, please cite the accompanying
paper. Machine-readable author and citation metadata are provided in
[`CITATION.cff`](CITATION.cff).

## License

This project is distributed under the [GNU General Public License v3.0](LICENSE).
