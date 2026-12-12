#!/usr/bin/env bash
set -euo pipefail

# Keep the conda PyPTO ahead of any system CANN site-packages.  An inherited
# PYTHONPATH containing the system pypto is ABI-incompatible with this checkout.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

# The serving launcher invokes the environment's Python by absolute path, so
# merely inheriting an interactive shell does not guarantee that PTOAS is on
# PATH.  Without the matching assembler, JIT leaves only host `.pto` files and
# the L3 worker later reports that no chip-level tasks exist.  Keep Python,
# PTOAS and the runtime in one pinned environment for both fresh builds and
# artifact audits.
export PYPTO_QWEN3_ENV_ROOT="${PYPTO_QWEN3_ENV_ROOT:-/data/disk/yzc/miniconda3/envs/pypto-qwen3}"
export PYPTO_QWEN3_PYTHON="${PYPTO_QWEN3_PYTHON:-$PYPTO_QWEN3_ENV_ROOT/bin/python}"
export PATH="$PYPTO_QWEN3_ENV_ROOT/bin:$PATH"
export PTOAS_ROOT="${PTOAS_ROOT:-$PYPTO_QWEN3_ENV_ROOT}"
export LD_LIBRARY_PATH="$PYPTO_QWEN3_ENV_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Qwen3's qkpv_plan is a large fused kernel; the PyPTO default of 60 seconds
# is too short on a cold device-local build.  Keep it overrideable for CI.
export PYPTO_PTOAS_TIMEOUT_SECONDS="${PYPTO_PTOAS_TIMEOUT_SECONDS:-300}"
if [[ ! -x "$PYPTO_QWEN3_PYTHON" ]]; then
  echo "PyPTO Python not executable: $PYPTO_QWEN3_PYTHON" >&2
  return 1 2>/dev/null || exit 1
fi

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

# A READY artifact contains device-specific chip binaries.  Loading an
# artifact produced on another NPU can appear healthy at the HTTP layer while
# silently invalidating a benchmark (or fail later during a long prefill).
# Keep this check in the launch environment so every serving entry point gets
# the same fail-closed behavior.
artifact_matches_device() {
  local artifact="$1"
  local device="$2"
  "${PYPTO_QWEN3_PYTHON:-python3}" - "$artifact" "$device" <<'PY'
import json
import os
import sys

root = os.path.abspath(sys.argv[1])
expected = str(sys.argv[2])
try:
    with open(os.path.join(root, "distributed_meta.json"), encoding="utf-8") as stream:
        metadata = json.load(stream)
    ids = metadata.get("distributed_config", {}).get("device_ids")
except (OSError, TypeError, ValueError):
    raise SystemExit(1)
if not isinstance(ids, list) or expected not in {str(value) for value in ids}:
    raise SystemExit(1)
PY
}

artifact_device_ids() {
  local artifact="$1"
  "${PYPTO_QWEN3_PYTHON:-python3}" - "$artifact" <<'PY'
import json
import os
import sys

try:
    with open(os.path.join(os.path.abspath(sys.argv[1]), "distributed_meta.json"), encoding="utf-8") as stream:
        ids = json.load(stream).get("distributed_config", {}).get("device_ids")
except (OSError, TypeError, ValueError):
    ids = None
print(",".join(str(value) for value in ids) if isinstance(ids, list) else "unknown")
PY
}

# Optional explicit READY artifacts.  This is useful when the persistent cache
# was produced by a compatible checkout but its source fingerprint no longer
# matches the current working tree.  Each path is still loaded through
# DistributedCompiledProgram.from_dir and therefore must contain chip binaries.
latest_ready() {
  local stage="$1"
  while read -r _timestamp candidate; do
    if artifact_matches_device "$candidate" "${PYPTO_QWEN3_DEVICE}"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done < <(find "$PYPTO_CACHE_DIR/artifacts" -path "*/ready/next_levels/${stage}/kernel_config.py" \
    -printf '%T@ %h/../..\n' 2>/dev/null | sort -nr)
}
# READY artifacts are tied to the device topology that produced them.  Keep
# automatic loading for the validated single-card path, but allow a caller to
# force a fresh device-local JIT build when moving to another NPU.  Reusing a
# chip binary compiled for a different device can hang during static-tensor
# upload before the HTTP server becomes ready.
if [[ "${PYPTO_QWEN3_LOAD_ARTIFACTS:-1}" == "1" ]]; then
  for artifact_spec in \
    "PYPTO_QWEN3_PREFILL_ARTIFACT:prefill_fwd" \
    "PYPTO_QWEN3_DECODE_ARTIFACT:decode_fwd" \
    "PYPTO_QWEN3_TOPK_SELECT_ARTIFACT:topk_select_fwd"; do
    artifact_var="${artifact_spec%%:*}"
    artifact_stage="${artifact_spec##*:}"
    artifact_path="${!artifact_var:-}"
    if [[ -n "$artifact_path" ]]; then
      if ! artifact_matches_device "$artifact_path" "${PYPTO_QWEN3_DEVICE}"; then
        echo "${artifact_var} is incompatible with NPU${PYPTO_QWEN3_DEVICE}: device_ids=$(artifact_device_ids "$artifact_path") path=$artifact_path" >&2
        return 1 2>/dev/null || exit 1
      fi
      export "$artifact_var=$artifact_path"
    else
      artifact_path="$(latest_ready "$artifact_stage" || true)"
      if [[ -n "$artifact_path" ]]; then
        export "$artifact_var=$artifact_path"
      else
        echo "no device-local READY ${artifact_stage} artifact for NPU${PYPTO_QWEN3_DEVICE}; falling back to JIT compilation" >&2
        unset "$artifact_var"
      fi
    fi
  done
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
