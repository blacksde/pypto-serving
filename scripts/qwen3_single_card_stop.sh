#!/usr/bin/env bash
set -euo pipefail

device="${PYPTO_QWEN3_DEVICE:-3}"
port="${PYPTO_QWEN3_PORT:-8898}"
state_dir="${PYPTO_QWEN3_STATE_DIR:-/tmp/pypto-qwen3-single-card}"
pid_file="$state_dir/qwen3-${device}-${port}.pid"
if [[ ! -f "$pid_file" ]]; then
  echo "no pid file: $pid_file"
  exit 0
fi
pid=$(cat "$pid_file")
if kill -0 "$pid" 2>/dev/null; then
  kill "$pid"
  for _ in {1..60}; do
    kill -0 "$pid" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
  fi
fi
rm -f "$pid_file"
echo "stopped pid=$pid"
