#!/usr/bin/env bash
# Shared vLLM lifecycle helpers; source this file from experiment scripts.
vllm_model_id() {
  case "$1" in
    qwen) echo "Qwen/Qwen3-VL-4B-Instruct" ;; kimi) echo "moonshotai/Kimi-VL-A3B-Instruct" ;;
    intern) echo "OpenGVLab/InternVL3_5-8B" ;; gemma) echo "google/gemma-3-4b-it" ;;
    deepseek) echo "deepseek-ai/deepseek-vl2-tiny" ;; nemotron) echo "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8" ;;
    *) echo "Unknown model: $1" >&2; return 1 ;;
  esac
}
start_vllm_server() {
  local model="$1" gpu="$2" port="$3" repo_root="$4" model_id
  model_id="$(vllm_model_id "$model")"
  mkdir -p "${repo_root}/logs"
  fuser -k "${port}/tcp" 2>/dev/null || true
  local -a args=(--port "$port" --enforce-eager --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.8}" --trust-remote-code --max-model-len 4096)
  [[ "${model_id,,}" == *nemotron* ]] && args+=(--default-chat-template-kwargs '{"enable_thinking": false}')
  sleep 1
  CUDA_VISIBLE_DEVICES="$gpu" vllm serve "$model_id" "${args[@]}" > "${repo_root}/logs/${model}_server.log" 2>&1 &
  SERVER_PID=$!
  until curl -sf "http://localhost:${port}/health" > /dev/null 2>&1; do
    sleep 3
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "ERROR: $model server died" >&2; return 1; }
  done
}
stop_vllm_server() {
  if [ -n "${SERVER_PID:-}" ]; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; unset SERVER_PID; fi
}
# Retry server start; vLLM's memory profiling aborts when other processes on a shared GPU
# change their allocation during startup.
start_vllm_server_retry() {
  local tries="${VLLM_START_TRIES:-30}" i
  for ((i = 1; i <= tries; i++)); do
    start_vllm_server "$@" && return 0
    echo "WARN: $1 server start failed (attempt $i/$tries), retrying in 60s" >&2
    stop_vllm_server; sleep 60
  done
  return 1
}
# Shared Qwen3-Embedding server for the text-fidelity objective (auto-detected on port 8699).
start_embedding_server() {
  local gpu="$1" repo_root="$2" port=8699
  curl -sf "http://localhost:${port}/health" > /dev/null 2>&1 && return 0
  CUDA_VISIBLE_DEVICES="$gpu" vllm serve Qwen/Qwen3-Embedding-0.6B --runner pooling --port "$port" \
    --enforce-eager --gpu-memory-utilization "${EMBED_GPU_UTIL:-0.08}" --max-model-len 4096 \
    > "${repo_root}/logs/embedding_server.log" 2>&1 &
  EMBED_PID=$!
  until curl -sf "http://localhost:${port}/health" > /dev/null 2>&1; do
    sleep 3
    kill -0 "$EMBED_PID" 2>/dev/null || { echo "ERROR: embedding server died" >&2; return 1; }
  done
}
