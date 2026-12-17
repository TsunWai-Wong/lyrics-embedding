#!/usr/bin/env bash
# Serve a run's merged model with vLLM: serving/serve.sh <run> [vLLM options]
# It needs Linux and an NVIDIA GPU. Stop it with Ctrl+C.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?usage: serving/serve.sh <run> [vLLM options]}
set -a; source .env; set +a

# fp16, because in fp32 vLLM's attention needs more shared memory than a T4 has.
exec uv run --frozen --project serving vllm serve "$OUTPUT_DIR/$run/merged" \
  --served-model-name "$run" --runner pooling --dtype float16 \
  --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}' "${@:2}"
