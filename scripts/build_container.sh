#!/bin/bash
set -euo pipefail

PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME="$(type -P apptainer || type -P singularity || true)"
[[ -n "$RUNTIME" ]] || { echo "[ERROR] Apptainer or Singularity is required." >&2; exit 1; }

OUTPUT="${1:-$PACKAGE_DIR/model_distillation_gsm.sif}"
DEFINITION="$PACKAGE_DIR/.devcontainer/container.def"
BUILD_ARGS=()
if [[ -n "${CONTAINER_BUILD_ARGS:-}" ]]; then
  read -r -a BUILD_ARGS <<< "$CONTAINER_BUILD_ARGS"
fi
mkdir -p "$(dirname "$OUTPUT")"
echo "[CONTAINER] runtime=$RUNTIME"
echo "[CONTAINER] definition=$DEFINITION"
echo "[CONTAINER] output=$OUTPUT"
"$RUNTIME" build "${BUILD_ARGS[@]}" "$OUTPUT" "$DEFINITION"
