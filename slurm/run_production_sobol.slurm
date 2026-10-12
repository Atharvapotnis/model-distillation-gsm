#!/bin/bash
# CPU-only Sobol postprocessing for one completed production distillation run.
# Submit with RUN_TAG=<production run folder> and an afterok dependency.
# Example: sbatch --dependency=afterok:<NF_JOB_ID> --export=ALL,RUN_TAG=... slurm/run_production_sobol.slurm
#SBATCH --partition=iam
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8-00:00:00
#SBATCH --job-name=mdgsm-sobol
#SBATCH --output=slurm-sobol-%j.out
set -euo pipefail
module load singularity 2>/dev/null || module load apptainer 2>/dev/null || true

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${PACKAGE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"
CONTAINER="${CONTAINER:-$PACKAGE_DIR/model_distillation_gsm.sif}"
RUN_TAG="${RUN_TAG:?Set RUN_TAG to a completed results/production directory name}"
RUN_DIR="$PACKAGE_DIR/results/production/$RUN_TAG"
SOBOL_DIR="$RUN_DIR/04_sobol/scalar_ptime_st002_q10q90_N4096_v1"
MPL_DIR="$PACKAGE_DIR/.runtime_cache/sobol_$RUN_TAG/matplotlib"
CONTAINER_MPL_DIR="/workspace/.runtime_cache/sobol_$RUN_TAG/matplotlib"
RUNTIME="$(type -P singularity || type -P apptainer || true)"

[[ -f "$CONTAINER" ]] || { echo "[ERROR] missing container: $CONTAINER" >&2; exit 2; }
[[ -f "$RUN_DIR/run_manifest.json" ]] || { echo "[ERROR] production manifest not found: $RUN_DIR" >&2; exit 2; }
[[ ! -e "$SOBOL_DIR/sobol_summary.json" ]] || { echo "[ERROR] Sobol result already exists: $SOBOL_DIR" >&2; exit 3; }
[[ -n "$RUNTIME" ]] || { echo "[ERROR] container runtime unavailable" >&2; exit 2; }
mkdir -p "$SOBOL_DIR" "$MPL_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS=1
echo "[SOBOL] run=$RUN_TAG output=$SOBOL_DIR cpu_threads=$OMP_NUM_THREADS base_samples=4096 threshold=0.002"

srun "$RUNTIME" exec --cleanenv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc \
  "cd /workspace && export PYTHONPATH=/workspace/src MPLCONFIGDIR='$CONTAINER_MPL_DIR' OMP_NUM_THREADS='$OMP_NUM_THREADS' MKL_NUM_THREADS='$MKL_NUM_THREADS' OPENBLAS_NUM_THREADS=1 && python3 scripts/run_sobol_stage.py --run-dir '/workspace/results/production/$RUN_TAG' --output-dir '/workspace/results/production/$RUN_TAG/04_sobol/scalar_ptime_st002_q10q90_N4096_v1' --base-samples 4096 --batch-size 256 --threshold 0.002"

test -f "$SOBOL_DIR/sobol_summary.json"
test -f "$SOBOL_DIR/relevant_parameters.json"
echo "[SOBOL COMPLETE] $SOBOL_DIR"
