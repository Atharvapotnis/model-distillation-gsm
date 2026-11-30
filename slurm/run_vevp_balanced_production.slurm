#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=8-00:00:00
#SBATCH --job-name=mdgsm-vevp-prod
#SBATCH --output=slurm-%j.out
#SBATCH --requeue
set -euo pipefail
module load singularity 2>/dev/null || module load apptainer 2>/dev/null || true

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${PACKAGE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"
CONTAINER="${CONTAINER:-$PACKAGE_DIR/model_distillation_gsm.sif}"
RUN_TAG="${RUN_TAG:-vevp_balanced_online_f3_f64_20k_seed1729_optcorrect_v2}"
TRUTH_CLASS="${TRUTH_CLASS:-VEVP}"
CANDIDATE_CLASS="${CANDIDATE_CLASS:-VEVP}"
# An unset override preserves the production YAML setting.
RECIPROCAL_ARGS=()
case "${RECIPROCAL_PARAMETERS:-}" in
  "") ;;
  true) RECIPROCAL_ARGS=(--reciprocal-parameters) ;;
  false) RECIPROCAL_ARGS=(--no-reciprocal-parameters) ;;
  *) echo "[ERROR] RECIPROCAL_PARAMETERS must be true or false" >&2; exit 2 ;;
esac
OUTPUT_DIR="$PACKAGE_DIR/results/production/$RUN_TAG"
CACHE_ROOT="$PACKAGE_DIR/.runtime_cache/$RUN_TAG"
CONTAINER_CACHE_ROOT="/workspace/.runtime_cache/$RUN_TAG"

for required in "$CONTAINER" "$PACKAGE_DIR/scripts/run_full_pipeline.py" "$PACKAGE_DIR/configs/production/vevp_balanced_reference.yaml"; do
  [[ -f "$required" ]] || { echo "[ERROR] missing required file: $required" >&2; exit 2; }
done
if [[ -f "$OUTPUT_DIR/run_manifest.json" ]] && grep -q '"status": "complete"' "$OUTPUT_DIR/run_manifest.json" && [[ -f "$OUTPUT_DIR/03_distillation/final_response_metrics.json" ]]; then
  if grep -q '"flow": "RMSprop"' "$OUTPUT_DIR/run_manifest.json" && grep -q '"critics": "AdamW"' "$OUTPUT_DIR/run_manifest.json"; then
    echo "[PRODUCTION] already complete under the paper optimizer contract: $OUTPUT_DIR"
    exit 0
  fi
  echo "[ERROR] completed run lacks the RMSprop/AdamW optimizer contract; choose a new RUN_TAG" >&2
  exit 4
fi

export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" CUDA_CACHE_PATH="$CACHE_ROOT/cuda" CUDA_DRIVER_LINK_DIR="$CACHE_ROOT/driver_link" MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$CUDA_DRIVER_LINK_DIR" "$MPLCONFIGDIR" "$OUTPUT_DIR"
exec 9>"$CACHE_ROOT/.run.lock"
flock -n 9 || { echo "[ERROR] another process owns the run/cache: $RUN_TAG" >&2; exit 3; }

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SINGULARITYENV_PYTHONUNBUFFERED=1 SINGULARITYENV_OMP_NUM_THREADS="$OMP_NUM_THREADS" SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$CONTAINER_CACHE_ROOT/torchinductor" SINGULARITYENV_TRITON_CACHE_DIR="$CONTAINER_CACHE_ROOT/triton" SINGULARITYENV_CUDA_CACHE_PATH="$CONTAINER_CACHE_ROOT/cuda" SINGULARITYENV_CUDA_DRIVER_LINK_DIR="$CONTAINER_CACHE_ROOT/driver_link" SINGULARITYENV_MPLCONFIGDIR="$CONTAINER_CACHE_ROOT/matplotlib" SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" SINGULARITYENV_GSM_REQUIRE_CUDA_COMPILE=1
RUNTIME="$(type -P singularity || type -P apptainer || true)"; [[ -n "$RUNTIME" ]] || { echo "[ERROR] container runtime unavailable" >&2; exit 1; }

RESUME_ARGS=()
LATEST="$(find "$OUTPUT_DIR/03_distillation/checkpoints" -mindepth 1 -maxdepth 1 -type d -name 'iteration_*' 2>/dev/null | sort | tail -1 || true)"
if [[ -n "$LATEST" ]] && [[ -f "$LATEST/training_state.pt" ]] && [[ -f "$LATEST/checkpoint.json" ]]; then
  grep -q '"name": "RMSprop"' "$LATEST/checkpoint.json" && grep -q '"name": "AdamW"' "$LATEST/checkpoint.json" || {
    echo "[ERROR] refusing to resume optimizer-incompatible checkpoint: $LATEST" >&2
    exit 4
  }
  RELATIVE="${LATEST#"$PACKAGE_DIR"/}"
  RESUME_ARGS=(--resume-from "/workspace/$RELATIVE")
  echo "[PRODUCTION] resuming from $LATEST"
else
  echo "[PRODUCTION] starting from iteration 1"
fi
echo "[PRODUCTION] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} truth=$TRUTH_CLASS candidate=$CANDIDATE_CLASS output=$OUTPUT_DIR"
echo "[PRODUCTION] online latent GP, 9 critics, batch=512, RMSprop/AdamW, float64 compiled CUDA"
echo "[PRODUCTION] reciprocal_parameters=${RECIPROCAL_PARAMETERS:-from production YAML}"

srun "$RUNTIME" exec --cleanenv --nv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc \
  "cd /workspace && export PYTHONPATH=/workspace/src && bash scripts/run_with_cuda_inductor.sh python3 scripts/run_full_pipeline.py \
  --config /workspace/configs/production/vevp_balanced_reference.yaml \
  --truth-class '$TRUTH_CLASS' \
  --candidate-class '$CANDIDATE_CLASS' \
  ${RECIPROCAL_ARGS[*]} \
  --output-dir '/workspace/results/production/$RUN_TAG' \
  ${RESUME_ARGS[*]}"

test -f "$OUTPUT_DIR/run_manifest.json"
test -f "$OUTPUT_DIR/03_distillation/checkpoints/iteration_00020000/training_state.pt"
test -f "$OUTPUT_DIR/03_distillation/final_response_metrics.json"
test "$(find "$TORCHINDUCTOR_CACHE_DIR" -type f | wc -l)" -gt 0 || { echo "[ERROR] strict Inductor cache is empty" >&2; exit 2; }
echo "[PRODUCTION COMPLETE] $OUTPUT_DIR"
