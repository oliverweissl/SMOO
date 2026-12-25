#!/usr/bin/env bash
# Random search baseline: same models, scenes, regimes, and evaluation budget as the NSGA-II
# runs, restricted to the inputs that passed the baseline filter in the NSGA-II run.
# Expects the shared embedding server on port 8699 (start_embedding_server in _vllm_server.sh);
# without it every run.py process loads its own in-process embedding model.
# Usage: [VLLM_GPU_UTIL=0.8] bash experiments/run_random_search.sh <gpu> [port] [models...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GPU="${1:-0}"; PORT="${2:-8700}"
shift $(( $# >= 2 ? 2 : $# ))
MODELS=( "$@" )
[ "${#MODELS[@]}" -eq 0 ] && MODELS=( qwen kimi intern nemotron )
source "${SCRIPT_DIR}/_vllm_server.sh"
cleanup() { stop_vllm_server; }
trap cleanup EXIT
for MODEL in "${MODELS[@]}"; do
  start_vllm_server_retry "$MODEL" "$GPU" "$PORT" "$REPO_ROOT"
  for MODE in multi image text; do
    CUDA_VISIBLE_DEVICES="$GPU" python "${SCRIPT_DIR}/run.py" --vlm "$MODEL" --mode "$MODE" --served-port "$PORT" --optimizer random
  done
  stop_vllm_server
done
