#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-4%3
#SBATCH --job-name=mdgsm-red-smoke
#SBATCH --output=slurm-%A_%a.out
set -euo pipefail
module load singularity 2>/dev/null || module load apptainer 2>/dev/null || true
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${PACKAGE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"; CONTAINER="${CONTAINER:-$PACKAGE_DIR/model_distillation_gsm.sif}"
TRUTHS=(E VE EVP VEEP VEVP); CANDIDATES=(E VE EVP VEEP VEVP_NO_ETA); LABELS=(E VE EVP VEEP VEVP_no_eta)
INDEX="$SLURM_ARRAY_TASK_ID"; TRUTH="${TRUTHS[$INDEX]}"; CANDIDATE="${CANDIDATES[$INDEX]}"; LABEL="${LABELS[$INDEX]}"
RUN_TAG="smoke_${LABEL}_seed1729_v1"; OUTPUT_DIR="$PACKAGE_DIR/results/smoke/reduced_matrix/$RUN_TAG"; CACHE_ROOT="$PACKAGE_DIR/.runtime_cache/$RUN_TAG"; CONTAINER_CACHE="/workspace/.runtime_cache/$RUN_TAG"
mkdir -p "$OUTPUT_DIR" "$CACHE_ROOT"/{torchinductor,triton,cuda,driver_link,matplotlib}
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" CUDA_CACHE_PATH="$CACHE_ROOT/cuda" CUDA_DRIVER_LINK_DIR="$CACHE_ROOT/driver_link" MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
export SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$CONTAINER_CACHE/torchinductor" SINGULARITYENV_TRITON_CACHE_DIR="$CONTAINER_CACHE/triton" SINGULARITYENV_CUDA_CACHE_PATH="$CONTAINER_CACHE/cuda" SINGULARITYENV_CUDA_DRIVER_LINK_DIR="$CONTAINER_CACHE/driver_link" SINGULARITYENV_MPLCONFIGDIR="$CONTAINER_CACHE/matplotlib" SINGULARITYENV_GSM_REQUIRE_CUDA_COMPILE=1
RUNTIME="$(type -P singularity || type -P apptainer)"
echo "[REDUCED SMOKE] truth=$TRUTH candidate=$CANDIDATE output=$OUTPUT_DIR"
srun "$RUNTIME" exec --cleanenv --nv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc \
  "cd /workspace && export PYTHONPATH=/workspace/src && bash scripts/run_with_cuda_inductor.sh python3 scripts/run_full_pipeline.py --output-dir /workspace/results/smoke/reduced_matrix/$RUN_TAG --truth-class $TRUTH --candidate-class $CANDIDATE --observation-seed 1729 --calibration-seed 1729 --gp-seed 1729 --nf-seed 1729 --calibration-starts 1 --calibration-max-nfev 40 --gp-starts 1 --gp-iterations 3 --iterations 2 --function-samples 8 --normalization-samples 32 --checkpoint-parameter-samples 64 --checkpoint-interval 1 --print-interval 1 --device cuda --dtype float64 --cuda-compile --smoke-resume-split 1"
srun "$RUNTIME" exec --cleanenv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc \
  "cd /workspace && export PYTHONPATH=/workspace/src MPLCONFIGDIR=/workspace/.runtime_cache/$RUN_TAG/matplotlib && python3 scripts/run_sobol_stage.py --run-dir /workspace/results/smoke/reduced_matrix/$RUN_TAG --output-dir /workspace/results/smoke/reduced_matrix/$RUN_TAG/04_sobol/smoke_q10q90_N16_st002 --base-samples 16 --batch-size 64 --threshold .002"
test -f "$OUTPUT_DIR/run_manifest.json"
test -f "$OUTPUT_DIR/03_distillation/checkpoints/iteration_00000002/parameter_marginals.png"
test -f "$OUTPUT_DIR/04_sobol/smoke_q10q90_N16_st002/sobol_summary.json"
echo "[REDUCED SMOKE COMPLETE] $LABEL"
