#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/qwen3_single_card_env.sh"

state_dir="${PYPTO_QWEN3_STATE_DIR:-/tmp/pypto-qwen3-single-card}"
mkdir -p "$state_dir"
pid_file="$state_dir/qwen3-${PYPTO_QWEN3_DEVICE}-${PYPTO_QWEN3_PORT}.pid"
log_file="$state_dir/qwen3-${PYPTO_QWEN3_DEVICE}-${PYPTO_QWEN3_PORT}.log"

if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
  echo "Qwen3 service already running: pid=$(cat "$pid_file")" >&2
  exit 1
fi

args=(
  --model "$PYPTO_QWEN3_MODEL_DIR" --backend npu --platform "${PYPTO_QWEN3_PLATFORM:-a2a3}"
  --device "$PYPTO_QWEN3_DEVICE" --host "${PYPTO_QWEN3_HOST:-0.0.0.0}"
  --port "$PYPTO_QWEN3_PORT"
  --max-model-len "${PYPTO_QWEN3_MAX_MODEL_LEN:-32768}"
  --max-num-seqs "${PYPTO_QWEN3_MAX_NUM_SEQS:-16}"
  --max-num-batched-tokens "${PYPTO_QWEN3_MAX_NUM_BATCHED_TOKENS:-8192}"
  --long-prefill-token-threshold "${PYPTO_QWEN3_LONG_PREFILL_TOKEN_THRESHOLD:-4096}"
  --enable-prefix-caching --ring-heap "${PYPTO_QWEN3_RING_HEAP:-2147483648}"
  --ring-task-window "${PYPTO_QWEN3_RING_TASK_WINDOW:-262144}"
  --ring-dep-pool "${PYPTO_QWEN3_RING_DEP_POOL:-262144}"
)
if [[ "${PYPTO_QWEN3_STATE_KV:-false}" == "true" ]]; then
  args+=(--enable-state-kv)
else
  args+=(--no-enable-state-kv)
fi

cd "${PYPTO_QWEN3_SERVING_ROOT:-$script_dir/..}"
if [[ "${PYPTO_QWEN3_FOREGROUND:-0}" == "1" ]]; then
  exec /data/disk/yzc/miniconda3/envs/pypto-qwen3/bin/pypto-serving "${args[@]}"
fi

nohup /data/disk/yzc/miniconda3/envs/pypto-qwen3/bin/pypto-serving "${args[@]}" \
  >"$log_file" 2>&1 < /dev/null &
pid=$!
echo "$pid" >"$pid_file"
echo "started pid=$pid log=$log_file"
