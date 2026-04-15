#!/bin/bash
#SBATCH --job-name=medix-rl
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --exclusive

# vllm_serve.sh - Start a vLLM OpenAI-compatible inference server
#
# Serves a model using vLLM with tensor parallelism across multiple GPUs,
# exposing an OpenAI-compatible API (chat completions, completions, etc.).
#
# Usage:
#   bash vllm_serve.sh [1]
#
# By default vLLM runs in the background (nohup). Logs go to VLLM_LOG; PID to VLLM_PID_FILE.
# Run in the foreground for debugging: FOREGROUND=1 bash vllm_serve.sh
#
# GPU selection:
#   By default, GPUS and TP_SIZE match the environment: if CUDA_VISIBLE_DEVICES
#   is already set (e.g. by a job scheduler), that list is used; otherwise all
#   GPUs reported by nvidia-smi are used as 0,1,...,N-1.
#   Override before running, e.g. GPUS=0,1 TP_SIZE=2 bash vllm_serve.sh
#
#   Single-node training + reward judge: serving the judge on all GPUs contends
#   with verl (same memory and SMs). Prefer dedicating GPUs to the judge only,
#   e.g. GPUS=0,1 TP_SIZE=2 and launch training with CUDA_VISIBLE_DEVICES=2,3
#   and trainer.n_gpus_per_node=2 (via EXTRA_VERL_ARGS), after aligning rollout
#   tensor_parallel_size with the reduced GPU count.
#
# Before running, configure the variables below:
#   MODEL        - HuggingFace model ID or local path to merged model
#   GPUS         - Optional. Comma-separated GPU IDs; default: 0..N-1 for all GPUs
#   PORT         - Port for the API server (default: 8080)
#   TP_SIZE      - Optional. Tensor parallel size; default: number of IDs in GPUS
#   MAX_LEN      - Maximum sequence length
#   GPU_MEM_UTIL - Fraction of GPU memory to use (0.0-1.0)
#
# Test the server with curl:
#   curl -X POST "http://localhost:${PORT}/v1/chat/completions" \
#     -H "Content-Type: application/json" \
#     --data '{
#       "model": "'"${MODEL}"'",
#       "messages": [{"role": "user", "content": "Hello!"}]
#     }'

# Accept model as first positional argument, fall back to default.
MODEL="${1:-Qwen/Qwen3-4B-Instruct-2507}"
PORT=8085
MAX_LEN=20096
GPU_MEM_UTIL=0.9

# Background: set FOREGROUND=1 to stay attached to the terminal.
VLLM_LOG="${VLLM_LOG:-/tmp/vllm_serve_${PORT}.log}"
VLLM_PID_FILE="${VLLM_PID_FILE:-/tmp/vllm_serve_${PORT}.pid}"

# Optional overrides; leave unset for auto-detection.
# GPUS="0,1"
# TP_SIZE=2

detect_gpu_count() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "error: nvidia-smi not found; cannot detect GPUs" >&2
        return 1
    fi
    local n
    n=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -cve '^[[:space:]]*$')
    if [ "${n:-0}" -lt 1 ]; then
        echo "error: nvidia-smi reported no GPUs" >&2
        return 1
    fi
    echo "$n"
}

gpu_list_zero_to_n() {
    local n="$1" i s=""
    for ((i = 0; i < n; i++)); do
        s+="${s:+,}${i}"
    done
    echo "$s"
}

tp_size_from_gpus_var() {
    local _gpus="$1"
    local -a ids
    IFS=',' read -ra ids <<< "${_gpus//[[:space:]]/}"
    echo "${#ids[@]}"
}

if [ -z "${GPUS:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        GPUS="${CUDA_VISIBLE_DEVICES}"
    else
        NUM_GPUS=$(detect_gpu_count) || exit 1
        GPUS=$(gpu_list_zero_to_n "$NUM_GPUS")
    fi
fi

if [ -z "${TP_SIZE:-}" ]; then
    TP_SIZE=$(tp_size_from_gpus_var "$GPUS")
fi

if [ "${TP_SIZE:-0}" -lt 1 ]; then
    echo "error: TP_SIZE must be >= 1" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES=$GPUS

VLLM_CMD=(
    vllm serve "$MODEL"
    --port "$PORT"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --tensor-parallel-size "$TP_SIZE"
    --max-model-len "$MAX_LEN"
)

if [ "${FOREGROUND:-0}" = "1" ]; then
    "${VLLM_CMD[@]}"
else
    touch "$VLLM_LOG"

    nohup "${VLLM_CMD[@]}" >>"$VLLM_LOG" 2>&1 &
    vllm_pid=$!
    echo "$vllm_pid" >"$VLLM_PID_FILE"
    echo "vLLM started in background (PID $vllm_pid)"
    echo "  log:  $VLLM_LOG"
    echo "  pid:  $VLLM_PID_FILE"
    echo "  stop: kill \$(cat $VLLM_PID_FILE)"
fi
