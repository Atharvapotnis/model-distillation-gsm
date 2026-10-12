#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=mdgsm-prod-preflight
#SBATCH --output=slurm-%j.out
set -euo pipefail

module load singularity 2>/dev/null || module load apptainer 2>/dev/null || true
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${PACKAGE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"
CONTAINER="${CONTAINER:-$PACKAGE_DIR/model_distillation_gsm.sif}"
RUN_TAG="production_shape_preflight_${SLURM_JOB_ID}"
OUTPUT_DIR="$PACKAGE_DIR/results/preflight/$RUN_TAG"
CACHE_ROOT="$PACKAGE_DIR/.runtime_cache/$RUN_TAG"
CONTAINER_CACHE_ROOT="/workspace/.runtime_cache/$RUN_TAG"

for required in "$CONTAINER" "$PACKAGE_DIR/scripts/run_full_pipeline.py"; do
  [[ -f "$required" ]] || { echo "[ERROR] missing required file: $required" >&2; exit 2; }
done

export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" CUDA_CACHE_PATH="$CACHE_ROOT/cuda" CUDA_DRIVER_LINK_DIR="$CACHE_ROOT/driver_link" MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$CUDA_DRIVER_LINK_DIR" "$MPLCONFIGDIR" "$OUTPUT_DIR"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SINGULARITYENV_PYTHONUNBUFFERED=1 SINGULARITYENV_OMP_NUM_THREADS="$OMP_NUM_THREADS" SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$CONTAINER_CACHE_ROOT/torchinductor" SINGULARITYENV_TRITON_CACHE_DIR="$CONTAINER_CACHE_ROOT/triton" SINGULARITYENV_CUDA_CACHE_PATH="$CONTAINER_CACHE_ROOT/cuda" SINGULARITYENV_CUDA_DRIVER_LINK_DIR="$CONTAINER_CACHE_ROOT/driver_link" SINGULARITYENV_MPLCONFIGDIR="$CONTAINER_CACHE_ROOT/matplotlib" SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" SINGULARITYENV_GSM_REQUIRE_CUDA_COMPILE=1

RUNTIME="$(type -P singularity || type -P apptainer || true)"
[[ -n "$RUNTIME" ]] || { echo "[ERROR] container runtime unavailable" >&2; exit 1; }
echo "[PREFLIGHT] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} output=$OUTPUT_DIR"
echo "[PREFLIGHT] production calibration/GP settings; online batch=512; float64 strict CUDA"

srun "$RUNTIME" exec --cleanenv --nv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc \
  "cd /workspace && export PYTHONPATH=/workspace/src && bash scripts/run_with_cuda_inductor.sh python3 scripts/run_full_pipeline.py \
  --output-dir '/workspace/results/preflight/$RUN_TAG' \
  --truth-class VEVP --observation-seed 1729 --calibration-seed 1729 --gp-seed 1729 --nf-seed 1729 \
  --calibration-starts 8 --calibration-max-nfev 800 --require-calibration-success \
  --gp-starts 5 --gp-iterations 250 \
  --iterations 2 --function-samples 512 --normalization-samples 32768 \
  --checkpoint-parameter-samples 8192 --checkpoint-interval 1 --print-interval 1 \
  --device cuda --dtype float64 --cuda-compile"

test -f "$OUTPUT_DIR/run_manifest.json"
test -f "$OUTPUT_DIR/03_distillation/checkpoints/iteration_00000002/training_state.pt"
grep -q '"active": true' "$OUTPUT_DIR/run_manifest.json"
grep -q '"fresh_iteration_draws_differ": true' "$OUTPUT_DIR/run_manifest.json"
test "$(find "$TORCHINDUCTOR_CACHE_DIR" -type f | wc -l)" -gt 0 || { echo "[ERROR] strict Inductor cache is empty" >&2; exit 2; }
echo "[PREFLIGHT PASS] production-shape online-GP CUDA pipeline completed"
