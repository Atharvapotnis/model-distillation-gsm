# Model Distillation for Incompressible Generalized Standard Materials

This repository contains the implementation accompanying the paper
*Statistical model distillation for discovery of inelastic constitutive models
with quantified uncertainty*.

The code supports the incompressible elastic (E), viscoelastic (VE),
elastoviscoplastic (EVP), viscoelasto-plastic (VEEP), and
viscoelastoviscoplastic (VEVP) model classes.

## Method

Each experiment follows six stages:

1. construct the nine T1--T5 strain protocols on event-aware integration grids;
2. generate independent heteroscedastic noisy stress observations and select the measurement
   grid with the spline-based gradient-zone method;
3. calibrate a positive full-VEVP model and extract the four F3 coordinates;
4. fit nine independent zero-mean exact ARD-RBF Gaussian processes by
   marginal-likelihood point estimation;
5. distil fresh correlated latent GP paths into a parameter distribution with
   a normalizing flow and one critic per protocol curve;
6. rank parameters using total-order Sobol indices aggregated first over
   physical time and then equally across curves.

The measurement-grid selector is the method used in the paper. A noise-weighted
cubic smoothing spline supplies the gradient-change score, after which
low-, medium-, and high-gradient regions receive duration- and score-aware
sampling densities. The resulting number of measurement points is data dependent.

The selected coordinates are partitioned deterministically by gradient zone:

- 70% condition the deterministic calibration and GP likelihood;
- the remaining 30% provide GP held-out diagnostics;
- 100% form the GP posterior query grid and NF target grid.

The default posterior is latent: observation noise is used in GP fitting but
is not added to posterior function paths. The nine fitted GP models remain in
memory, and a fresh correlated batch is sampled at every NF iteration.

## Installation

Python 3.10 is required. For local CPU development:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/cpu-ci.txt
python -m pip install --no-deps -e .
pytest
```

The supported paper environment is Python 3.10. Exact direct dependency
versions are recorded in `requirements/paper.txt` (CUDA container) and
`requirements/cpu-ci.txt` (CPU continuous integration); `pyproject.toml`
uses the same exact pins.

GPU production runs use the self-contained Apptainer/Singularity definition.
Build the large image locally in this repository (the generated `.sif` is
intentionally excluded from version control):

```bash
bash scripts/build_container.sh
```

This creates `model_distillation_gsm.sif`. A different output path can be
passed as the first argument. On systems requiring an unprivileged build, use
`CONTAINER_BUILD_ARGS=--fakeroot bash scripts/build_container.sh`. The Slurm
launchers resolve this repository from `SLURM_SUBMIT_DIR` and require no files
from a parent project.

## Quick start

Build and visualize the nine measurement grids:

```bash
PYTHONPATH=src python scripts/build_measurement_dataset.py \
  --output-dir results/measurement_grid_seed1729 \
  --truth-class VEVP \
  --observation-seed 1729
```

Build the deterministic calibration and F3 features:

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

From the `model_distillation_GSM` repository root, run the CUDA compilation
and checkpoint-resume smoke test:

```bash
sbatch slurm/run_cuda_smoke.slurm
```

Run the balanced-reference VEVP experiment:

```bash
sbatch slurm/run_vevp_balanced_production.slurm
```

The launcher passes `configs/production/vevp_balanced_reference.yaml` to the
pipeline. That production YAML, in turn, references
`configs/measurement_grid/spline_adaptive.yaml`. These files are executable
configuration sources rather than descriptive copies; their resolved paths
and effective seed values are recorded in `run_manifest.json`. Explicit CLI
options may be used as documented overrides.

The production defaults are float64 CUDA, strict TorchInductor compilation,
20,000 NF iterations, 512 fresh GP paths per iteration, pointwise measurement
normalization, equal weighting of the nine critics, RMSprop for the NF,
AdamW for the critics, and checkpoints every 1,000 iterations.

Run Sobol analysis after a completed distillation:

```bash
PYTHONPATH=src python scripts/run_sobol_stage.py \
  --run-dir results/production/<run-name> \
  --output-dir results/production/<run-name>/04_sobol/scalar_ptime_st002_q10q90_N4096 \
  --base-samples 4096 \
  --threshold 0.002
```

Evaluate the paper's one-branch Maxwell relaxation fingerprint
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

An arbitrary nonempty subset of the seven full-VEVP parameters can also be
used without defining a new named class:

```bash
PYTHONPATH=src python scripts/run_full_pipeline.py \
  --output-dir results/custom_G_sigmaY_Hiso \
  --truth-class VEVP \
  --candidate-parameters G,sigma_y,H_iso \
  --device cpu \
  --iterations 100
```

`--candidate-parameters` overrides `--candidate-class`. Unlisted mechanisms
are embedded using the mechanically inactive defaults documented in
`distillation/evaluator.py`; the exact ordered subset is recorded in the run
manifest and is reused by Sobol postprocessing.

## Output layout

```text
<run>/
  01_measurement_grid/       noisy observations, selected coordinates, plots
  02_calibration_f3/      calibrated VEVP parameters and F3 arrays
  03_distillation/        NF checkpoints, parameter marginals, final response metrics
  04_sobol/               pathwise, curvewise, and aggregate Sobol results
  run_manifest.json       seeds, grids, candidate space, and runtime checks
```

Every checkpoint stores the flow, critics, optimizers, schedulers, RNG states,
training histories, and an independent parameter sample. Interrupted runs can
therefore resume from the latest complete checkpoint.

## Repeated studies

Study definitions are in `configs/studies/`. Generate either deterministic
task design without starting computation:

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

Submit the production arrays (four concurrent, cache-isolated A100 tasks):

```bash
bash slurm/submit_vevp_50seeds.sh
bash slurm/submit_model_discovery_4x10.sh
```

Each array element is resumable and owns separate TorchInductor, Triton, CUDA,
driver-link, and Matplotlib cache directories. Aggregate a study at any time;
incomplete tasks remain explicitly marked:

```bash
PYTHONPATH=src python scripts/aggregate_study.py \
  --study-dir results/studies/vevp_fixedtruth_50seeds
```

Across repeated trials, observation, GP, and NF seeds advance with the trial
index. In the 4×10 design, truth classes
are interleaved so each four-task wave uses the same paired trial seeds.
Sobol analysis supplies quantitative screening evidence; it does **not** act as
an automatic model-class classifier. The final reduced class is a human,
mechanics-informed decision that considers grouped constitutive mechanisms,
limiting behavior, and parameter compensation together with the Sobol output.
The model-discovery YAML records these decisions explicitly (including the
VEEP trial-000 `VEVP_NO_ETA` intermediate case) so they are auditable and
reproducible. Each task still completes the full-VEVP run and Sobol stage
before starting the recorded reduced run, and stores the scalar Sobol
selections in its task result.

All random seeds, coordinate contracts, GP settings, NF settings, and Sobol
aggregation rules are recorded in the configuration and output manifests.
`aggregate_study.py` writes raw trial-level parameter inclusion; curvewise,
complete-grid point-weighted, and equal-curve GP/NF response metrics; and the
four-time Maxwell-fingerprint coverage. Response outputs include raw RMSE in
stress units, the true peak used for normalization, peak-normalized RMSE,
$R^2$, and 95% coverage. They use the complete measurement grid and are
computed only after training.

## Repository map

- `src/model_distillation_gsm/mechanics/`: incompressible constitutive solvers
- `src/model_distillation_gsm/protocols/`: T1--T5 protocols and integration grids
- `src/model_distillation_gsm/data/`: observation noise and measurement-grid selection
- `src/model_distillation_gsm/calibration/`: full-VEVP deterministic calibration
- `src/model_distillation_gsm/features/`: F3 feature construction
- `src/model_distillation_gsm/gp/`: exact GP fitting and posterior samplers
- `src/model_distillation_gsm/distillation/`: NF, critics, evaluator, and training
- `src/model_distillation_gsm/workflows/`: reusable pipeline components
- `scripts/`: command-line entry points and plotting tools
- `slurm/`: isolated CUDA smoke and production launchers
- `tests/`: numerical, data-contract, GP, and checkpoint tests
- `.github/workflows/ci.yml`: pinned CPU tests, launcher checks, and study-design checks

## Citation and license

Author and citation metadata are provided in `CITATION.cff`.
