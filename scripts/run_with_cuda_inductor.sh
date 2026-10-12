#!/bin/bash
# Make the host CUDA driver discoverable to Triton inside Apptainer/Singularity.

set -euo pipefail

LINK_DIR="${CUDA_DRIVER_LINK_DIR:-/tmp/model-distillation-gsm-cuda-driver}"
mkdir -p "$LINK_DIR"

driver_source=""
for candidate in \
  /.singularity.d/libs/libcuda.so \
  /.singularity.d/libs/libcuda.so.1 \
  /usr/lib/x86_64-linux-gnu/libcuda.so \
  /usr/lib/x86_64-linux-gnu/libcuda.so.1 \
  /usr/lib64/libcuda.so \
  /usr/lib64/libcuda.so.1
do
  if [[ -e "$candidate" ]]; then
    driver_source="$candidate"
    break
  fi
done

if [[ -n "$driver_source" ]]; then
  ln -sfn "$driver_source" "$LINK_DIR/libcuda.so"
  export TRITON_LIBCUDA_PATH="$LINK_DIR"
  export LIBRARY_PATH="$LINK_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="$LINK_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "[CUDA] compiler driver link: $LINK_DIR/libcuda.so -> $driver_source"
elif [[ "${GSM_REQUIRE_CUDA_COMPILE:-}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  echo "[ERROR] CUDA compilation is mandatory, but libcuda.so was not exposed inside the container." >&2
  exit 4
else
  echo "[WARN] libcuda.so was not exposed inside the container; CUDA compilation may be unavailable." >&2
fi

exec "$@"
