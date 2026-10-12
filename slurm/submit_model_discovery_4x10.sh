#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${PACKAGE_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}}"
CONTAINER="${CONTAINER:-$PACKAGE_DIR/model_distillation_gsm.sif}"
STUDY_DIR="${STUDY_DIR:-$PACKAGE_DIR/results/studies/model_discovery_4x10}"
RUNTIME="$(type -P singularity || type -P apptainer || true)"
[[ -n "$RUNTIME" && -f "$CONTAINER" ]] || { echo "[ERROR] container/runtime unavailable" >&2; exit 1; }
[[ "$STUDY_DIR" == "$PACKAGE_DIR"/* ]] || { echo "[ERROR] STUDY_DIR must be inside PACKAGE_DIR" >&2; exit 2; }
mkdir -p "$STUDY_DIR/logs"

"$RUNTIME" exec --cleanenv --no-home --bind "$PACKAGE_DIR:/workspace" "$CONTAINER" bash -lc \
  "cd /workspace && export PYTHONPATH=/workspace/src && python3 scripts/generate_study_design.py \
  --config configs/studies/model_discovery_4x10.yaml \
  --output-dir '/workspace/${STUDY_DIR#"$PACKAGE_DIR"/}' --workers 4"

JOB_ID="$(sbatch --parsable --job-name=mdgsm-discovery40 --array=0-39%4 --output="$STUDY_DIR/logs/slurm-%A_%a.out" \
  --export=ALL,PACKAGE_DIR="$PACKAGE_DIR",CONTAINER="$CONTAINER",STUDY_DIR="$STUDY_DIR" \
  "$PACKAGE_DIR/slurm/run_study_task.slurm")"
echo "[SUBMITTED] 4x10 model-discovery study job=$JOB_ID study=$STUDY_DIR"
