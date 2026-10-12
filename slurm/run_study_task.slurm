#!/bin/bash
#SBATCH --partition=iam
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=8-00:00:00
#SBATCH --job-name=mdgsm-study
#SBATCH --output=slurm-%A_%a.out
#SBATCH --requeue

set -euo pipefail
module load singularity 2>/dev/null || module load apptainer 2>/dev/null || true

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${PACKAGE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"
CONTAINER="${CONTAINER:-$PACKAGE_DIR/model_distillation_gsm.sif}"
: "${STUDY_DIR:?STUDY_DIR must name a generated study directory}"
: "${SLURM_ARRAY_TASK_ID:?This launcher must run as a Slurm array}"

[[ "$STUDY_DIR" = /* ]] || STUDY_DIR="$PACKAGE_DIR/$STUDY_DIR"
for required in "$CONTAINER" "$STUDY_DIR/study_design.json" "$STUDY_DIR/tasks/task_$(printf '%03d' "$SLURM_ARRAY_TASK_ID").json"; do
  [[ -f "$required" ]] || { echo "[ERROR] missing required file: $required" >&2; exit 2; }
done

STUDY_NAME="$(basename "$STUDY_DIR")"
RUN_TAG="${STUDY_NAME}_task_$(printf '%03d' "$SLURM_ARRAY_TASK_ID")"
CACHE_ROOT="$PACKAGE_DIR/.runtime_cache/$RUN_TAG"
CONTAINER_CACHE_ROOT="/workspace/.runtime_cache/$RUN_TAG"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda"
export CUDA_DRIVER_LINK_DIR="$CACHE_ROOT/driver_link"
export MPLCONFIGDIR="$CACHE_ROOT/matplotlib"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$CUDA_DRIVER_LINK_DIR" "$MPLCONFIGDIR"
exec 9>"$CACHE_ROOT/.run.lock"
flock -n 9 || { echo "[ERROR] another process owns $RUN_TAG" >&2; exit 3; }

export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}" PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SINGULARITYENV_PYTHONUNBUFFERED=1 SINGULARITYENV_OMP_NUM_THREADS="$OMP_NUM_THREADS"
export SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$CONTAINER_CACHE_ROOT/torchinductor"
export SINGULARITYENV_TRITON_CACHE_DIR="$CONTAINER_CACHE_ROOT/triton"
export SINGULARITYENV_CUDA_CACHE_PATH="$CONTAINER_CACHE_ROOT/cuda"
export SINGULARITYENV_CUDA_DRIVER_LINK_DIR="$CONTAINER_CACHE_ROOT/driver_link"
export SINGULARITYENV_MPLCONFIGDIR="$CONTAINER_CACHE_ROOT/matplotlib"
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF"
export SINGULARITYENV_GSM_REQUIRE_CUDA_COMPILE=1

RUNTIME="$(type -P singularity || type -P apptainer || true)"
[[ -n "$RUNTIME" ]] || { echo "[ERROR] container runtime unavailable" >&2; exit 1; }
RELATIVE_STUDY="${STUDY_DIR#"$PACKAGE_DIR"/}"
echo "[STUDY] name=$STUDY_NAME task=$SLURM_ARRAY_TASK_ID host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"
echo "[STUDY] isolated cache=$CACHE_ROOT"

srun "$RUNTIME" exec --cleanenv --nv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc \
  "cd /workspace && export PYTHONPATH=/workspace/src && bash scripts/run_with_cuda_inductor.sh python3 scripts/run_study_task.py \
  --study-dir '/workspace/$RELATIVE_STUDY' --task-index '$SLURM_ARRAY_TASK_ID'"

test "$(find "$TORCHINDUCTOR_CACHE_DIR" -type f | wc -l)" -gt 0 || { echo "[ERROR] strict Inductor cache is empty" >&2; exit 4; }
echo "[STUDY TASK COMPLETE] $STUDY_NAME task=$SLURM_ARRAY_TASK_ID"
