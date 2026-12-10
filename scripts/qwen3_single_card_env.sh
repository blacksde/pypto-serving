#!/usr/bin/env bash
set -euo pipefail

# Keep the conda PyPTO ahead of any system CANN site-packages.  An inherited
# PYTHONPATH containing the system pypto is ABI-incompatible with this checkout.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

export PYPTO_QWEN3_MODEL_DIR="${PYPTO_QWEN3_MODEL_DIR:-/data/disk/modelnei/Qwen3-14B}"
export PYPTO_QWEN3_DEVICE="${PYPTO_QWEN3_DEVICE:-3}"
export PYPTO_QWEN3_PORT="${PYPTO_QWEN3_PORT:-8898}"
export PYPTO_LIB_ROOT="${PYPTO_LIB_ROOT:-/data/disk/yzc/stateful_infra/pypto-serving/pypto-lib}"
export PTO_ISA_ROOT="${PTO_ISA_ROOT:-/data/disk/yzc/pypto-stack/pto-isa}"
export TORCH_DEVICE_BACKEND_AUTOLOAD="${TORCH_DEVICE_BACKEND_AUTOLOAD:-1}"
# Decode's paged KV/RoPE kernel is deliberately compiled for the 32K serving
# profile while prefill remains chunked at 4096 tokens.
export PTO2_MANUAL_MAX_SEQ="${PTO2_MANUAL_MAX_SEQ:-32768}"

# Persistent JIT cache.  The cache is keyed by source, runtime ABI, device
# topology and shapes; using it avoids an accidental host-only rebuild.  Set
# PYPTO_CACHE_DIR to a matching cache when running on another checkout.
export PYPTO_CACHE="${PYPTO_CACHE:-1}"
export PYPTO_CACHE_DIR="${PYPTO_CACHE_DIR:-/data/disk/yzc/stateful_infra/.pypto-jit-cache-32768}"

# Optional explicit READY artifacts.  This is useful when the persistent cache
# was produced by a compatible checkout but its source fingerprint no longer
# matches the current working tree.  Each path is still loaded through
# DistributedCompiledProgram.from_dir and therefore must contain chip binaries.
latest_ready() {
  local stage="$1"
  find "$PYPTO_CACHE_DIR/artifacts" -path "*/ready/next_levels/${stage}/kernel_config.py" \
    -printf '%T@ %h/../..\n' 2>/dev/null | sort -nr | awk 'NR==1 {print $2}'
}
# READY artifacts are tied to the device topology that produced them.  Keep
# automatic loading for the validated single-card path, but allow a caller to
# force a fresh device-local JIT build when moving to another NPU.  Reusing a
# chip binary compiled for a different device can hang during static-tensor
# upload before the HTTP server becomes ready.
if [[ "${PYPTO_QWEN3_LOAD_ARTIFACTS:-1}" == "1" ]]; then
  export PYPTO_QWEN3_PREFILL_ARTIFACT="${PYPTO_QWEN3_PREFILL_ARTIFACT:-$(latest_ready prefill_fwd)}"
  export PYPTO_QWEN3_DECODE_ARTIFACT="${PYPTO_QWEN3_DECODE_ARTIFACT:-$(latest_ready decode_fwd)}"
  export PYPTO_QWEN3_TOPK_SELECT_ARTIFACT="${PYPTO_QWEN3_TOPK_SELECT_ARTIFACT:-$(latest_ready topk_select_fwd)}"
else
  unset PYPTO_QWEN3_PREFILL_ARTIFACT PYPTO_QWEN3_DECODE_ARTIFACT PYPTO_QWEN3_TOPK_SELECT_ARTIFACT
fi

if [[ ! -d "$PYPTO_LIB_ROOT/models/qwen3_14b" ]]; then
  echo "Qwen3-14B pypto-lib kernels not found under PYPTO_LIB_ROOT=$PYPTO_LIB_ROOT" >&2
  return 1 2>/dev/null || exit 1
fi
if [[ ! -d "$PYPTO_CACHE_DIR" ]]; then
  echo "PYPTO_CACHE_DIR does not exist: $PYPTO_CACHE_DIR" >&2
  return 1 2>/dev/null || exit 1
fi
