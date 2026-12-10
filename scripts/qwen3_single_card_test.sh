#!/usr/bin/env bash
set -euo pipefail

port="${PYPTO_QWEN3_PORT:-8898}"
base="http://127.0.0.1:$port"
curl --noproxy '*' --fail --silent --show-error "$base/health"
printf '\n'
curl --noproxy '*' --fail --silent --show-error "$base/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-14B","prompt":"Huawei is","max_tokens":8,"temperature":0.0}'
printf '\n'
