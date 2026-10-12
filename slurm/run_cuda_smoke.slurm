#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --comment=force_cpus
# TorchInductor must lower the complete fixed integration histories for all
# nine curves.  Two compile workers and a two-hour limit proved insufficient
# on job 173563 (Slurm TIMEOUT, with no Python/CUDA exception).
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdgsm-smoke
#SBATCH --output=slurm-%j.out
set -euo pipefail
module load singularity 2>/dev/null || module load apptainer 2>/dev/null || true
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${PACKAGE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"; CONTAINER="${CONTAINER:-$PACKAGE_DIR/model_distillation_gsm.sif}"
RUN_TAG="cuda_smoke_${SLURM_JOB_ID}"; OUTPUT_DIR="$PACKAGE_DIR/results/smoke/$RUN_TAG"; CACHE_ROOT="$PACKAGE_DIR/.runtime_cache/$RUN_TAG"; CONTAINER_CACHE_ROOT="/workspace/.runtime_cache/$RUN_TAG"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" CUDA_CACHE_PATH="$CACHE_ROOT/cuda" CUDA_DRIVER_LINK_DIR="$CACHE_ROOT/driver_link" MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$CUDA_DRIVER_LINK_DIR" "$MPLCONFIGDIR" "$OUTPUT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SINGULARITYENV_PYTHONUNBUFFERED=1 SINGULARITYENV_OMP_NUM_THREADS="$OMP_NUM_THREADS" SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$CONTAINER_CACHE_ROOT/torchinductor" SINGULARITYENV_TRITON_CACHE_DIR="$CONTAINER_CACHE_ROOT/triton" SINGULARITYENV_CUDA_CACHE_PATH="$CONTAINER_CACHE_ROOT/cuda" SINGULARITYENV_CUDA_DRIVER_LINK_DIR="$CONTAINER_CACHE_ROOT/driver_link" SINGULARITYENV_MPLCONFIGDIR="$CONTAINER_CACHE_ROOT/matplotlib" SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" SINGULARITYENV_GSM_REQUIRE_CUDA_COMPILE=1
RUNTIME="$(type -P singularity || type -P apptainer || true)"; [[ -n "$RUNTIME" ]] || { echo "[ERROR] container runtime unavailable" >&2; exit 1; }; [[ -f "$CONTAINER" ]] || { echo "[ERROR] missing $CONTAINER" >&2; exit 1; }
echo "[SMOKE] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} output=$OUTPUT_DIR"; echo "[SMOKE] isolated_cache=$CACHE_ROOT"
srun "$RUNTIME" exec --cleanenv --nv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc "cd /workspace && export PYTHONPATH=/workspace/src && bash scripts/run_with_cuda_inductor.sh python3 scripts/run_full_pipeline.py --output-dir '/workspace/results/smoke/$RUN_TAG' --truth-class VEVP --observation-seed 1729 --calibration-seed 1729 --gp-seed 1729 --nf-seed 1729 --calibration-starts 1 --calibration-max-nfev 12 --gp-starts 1 --gp-iterations 8 --iterations 12 --smoke-resume-split 6 --function-samples 8 --normalization-samples 32 --checkpoint-parameter-samples 64 --checkpoint-interval 6 --print-interval 1 --device cuda --dtype float64 --cuda-compile"
test -f "$OUTPUT_DIR/run_manifest.json"; test -f "$OUTPUT_DIR/03_distillation/checkpoints/iteration_00000012/training_state.pt"
test "$(find "$TORCHINDUCTOR_CACHE_DIR" -type f | wc -l)" -gt 0 || { echo "[ERROR] strict Inductor cache is empty" >&2; exit 2; }
echo "[SMOKE PASS] online-GP CUDA pipeline and checkpoint resume completed"
