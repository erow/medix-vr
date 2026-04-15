#!/bin/bash
#SBATCH --job-name=medix-rl
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=24:00:00


usage() {
  cat <<EOF
---------------------------------------------------------------------------
Configure via environment (defaults match the former per-model example scripts).

  MODEL_PATH       Hugging Face id or local path (required for real runs).
  REWARD_FUNCTION  "medical" | "medical.py" | "medical_vr" | "medical_vr.py" |
                    "medix_vr" | "medix_vr.py"
  OBJECTIVE        "GRPO" | "DAPO" (case-insensitive)

Optional:
  EXPERIMENT_NAME           Override run / checkpoint folder name.
  N_GPUS_PER_NODE           Default: 4 (set to match #SBATCH --gres).
  VAL_FREQ                  Validation every N training steps (default: 50). The repo
                            config defaults to 5, which re-validates the full test set
                            often and can idle GPUs for minutes each time.
  EXTRA_VERL_ARGS           space-separated extra overrides, e.g.:
                            'worker.rollout.tensor_parallel_size=4 worker.actor.fsdp.torch_dtype=bf16'
                            For Qwen2.5-VL-7B-style GRPO (GSPO), add:
                            'worker.actor.loss_type=gspo_token worker.actor.loss_avg_mode=seq worker.actor.clip_ratio_low=3e-4 worker.actor.clip_ratio_high=4e-4'

  MEDICAL_REWARD_OPENAI_BASE_URL  If set, use this external vLLM/OpenAI endpoint as
                                  the reward judge. If unset, a local vLLM server is
                                  started automatically on the head node.
  MEDICAL_REWARD_JUDGE_MODEL      Model served by the local vLLM (default: Qwen/Qwen3-4B-Instruct-2507).
  VLLM_PORT                       Port for the local vLLM server (default: 8085).
  VLLM_GPUS                       Comma-separated GPU IDs for local vLLM (default: auto).

  Multi-node Ray (Slurm): set #SBATCH --nodes=N (N>1) and match GPUs per node. The script
  starts a Ray cluster (head + workers) like the Isambard distributed inference tutorial,
  then runs the VERL driver with RAY_ADDRESS set. Optional: RAY_PORT (default 6379), and on
  Isambard-AI export LOAD_BRICS_NCCL=1 to module load brics/nccl before ray start.

Submit examples:
  sbatch --export=ALL,MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct,REWARD_FUNCTION=medical,OBJECTIVE=DAPO \
      training/launch_medix_slurm.sh

  # multi-node training (2 nodes, 4 GPUs each)
  export MODEL_PATH=... REWARD_FUNCTION=medical_vr OBJECTIVE=GRPO
  sbatch --nodes=2 --gpus=8 training/launch_medix_slurm.sh
---------------------------------------------------------------------------

EOF
}
if [[ "$1" == "help" || "$1" == "-h" ]]; then
    usage
    exit 0
fi

module purge
module load brics/nccl brics/aws-ofi-nccl
module load cuda/12.6
module load gcc-native/12.3
source /lus/lfs1aip2/projects/u6gd/runtime/miniforge3/bin/activate medix-r1

echo $PATH
set -euo pipefail
set -x

export MEDICAL_REWARD_JUDGE_MODEL="${MEDICAL_REWARD_JUDGE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
export SLURM_GPUS_PER_NODE="${SLURM_GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-4}}"
# export TQDM_DISABLE="True"
RAY_PORT="${RAY_PORT:-6379}"
VLLM_PORT="${VLLM_PORT:-8085}"
NUM_NODES="${SLURM_JOB_NUM_NODES:-1}"

# ---------------------------------------------------------------------------
# JIT / compiler caches → node-local /tmp to avoid Lustre flock errors.
# flashinfer FileLock fails with ESTALE (errno 116) when the lock file lives
# on a networked filesystem that does not support POSIX advisory locks.
# torchinductor and triton also write temp files that race across ranks when
# the cache dir is shared; per-job subdirectories eliminate the collision.
# ---------------------------------------------------------------------------
_JOB_CACHE_TAG="${SLURM_JOB_ID:-$$}"
export FLASHINFER_CACHE_DIR="${FLASHINFER_CACHE_DIR:-/tmp/flashinfer_${_JOB_CACHE_TAG}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_${_JOB_CACHE_TAG}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_${_JOB_CACHE_TAG}}"
mkdir -p "${FLASHINFER_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"

SCRIPT_DIR="/home/u6gd/jw02425.u6gd/MediX-R1/training"
TRAINING_ROOT="/home/u6gd/jw02425.u6gd/MediX-R1/training"

# ---------------------------------------------------------------------------
# Node / IP resolution
# HEAD_NODE and HEAD_IP are always set so every code path can use them.
# ---------------------------------------------------------------------------

# Try Slingshot HSN name, then plain hostname, then srun hostname -I.
ray_slurm_node_ip() {
    local n="$1" ip=""
    if command -v dig >/dev/null 2>&1; then
        ip=$(dig +short "${n}-hsn0" 2>/dev/null | head -1)
        [[ -z "$ip" ]] && ip=$(dig +short "${n}" 2>/dev/null | head -1)
    fi
    if [[ -z "$ip" ]]; then
        ip=$(srun --nodes=1 --ntasks=1 -w "$n" hostname -I 2>/dev/null | awk '{print $1}' || true)
    fi
    printf '%s' "$ip"
}

if [[ -n "${SLURM_NODELIST:-}" ]]; then
    HEAD_NODE="$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)"
else
    HEAD_NODE="$(hostname -s)"
fi

if [[ "${NUM_NODES}" -gt 1 ]]; then
    HEAD_IP="${HEAD_IP:-$(ray_slurm_node_ip "$HEAD_NODE")}"
    if [[ -z "$HEAD_IP" ]]; then
        echo "Could not resolve IP for head node ${HEAD_NODE}; export HEAD_IP before sbatch or fix DNS/hsn0 naming." >&2
        exit 1
    fi
else
    # Single node: use loopback so Ray and vLLM bind to a reachable address.
    HEAD_IP="${HEAD_IP:-127.0.0.1}"
fi

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
REWARD_FUNCTION="${REWARD_FUNCTION:-medical}"
OBJECTIVE="${OBJECTIVE:-GRPO}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-${SLURM_GPUS_PER_NODE}}"
TRAINER_N_GPUS_PER_NODE="${N_GPUS_PER_NODE}"

# GPUs for the on-head reward judge (comma-separated). Default: GPU 0 only.
VLLM_JUDGE_GPUS="${VLLM_JUDGE_GPUS:-0}"
# Head-node GPUs left for Ray after reserving the judge (comma-separated). Default: 1..N-1 on single-node runs.
RAY_HEAD_GPUS="${RAY_HEAD_GPUS:-}"
LOCAL_REWARD_JUDGE_STARTED=0
HEAD_RAY_NUM_GPUS="${N_GPUS_PER_NODE}"

start_local_vllm() {
    local judge_model="$1"
    local log="${VLLM_LOG:-/tmp/vllm_reward_${SLURM_JOB_ID:-$$}_${VLLM_PORT}.log}"
    : >"${log}"
    export CUDA_VISIBLE_DEVICES="${VLLM_JUDGE_GPUS}"
    local tp="${VLLM_JUDGE_TP:-}"
    if [[ -z "${tp}" ]]; then
        tp=$(echo "${VLLM_JUDGE_GPUS}" | awk -F, '{print NF}')
    fi
    nohup vllm serve "${judge_model}" \
        --port "${VLLM_PORT}" \
        --host "127.0.0.1" \
        --gpu-memory-utilization "${VLLM_GPU_MEM_UTIL:-0.85}" \
        --tensor-parallel-size "${tp}" \
        --max-model-len "${VLLM_MAX_MODEL_LEN:-20096}" \
        >>"${log}" 2>&1 &
    echo $! >"/tmp/vllm_reward_${SLURM_JOB_ID:-$$}_${VLLM_PORT}.pid"
    export MEDICAL_REWARD_OPENAI_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1"
    export MEDICAL_REWARD_OPENAI_API_KEY="${MEDICAL_REWARD_OPENAI_API_KEY:-dummy}"
    echo "Started local reward vLLM (PID $(cat "/tmp/vllm_reward_${SLURM_JOB_ID:-$$}_${VLLM_PORT}.pid")), log: ${log}"
}

configure_local_reward_judge() {
    if [[ -n "${MEDICAL_REWARD_OPENAI_BASE_URL:-}" ]]; then
        echo "Using external reward endpoint: ${MEDICAL_REWARD_OPENAI_BASE_URL}"
        return 0
    fi
    if [[ "${NUM_NODES}" -gt 1 ]]; then
        echo "Multi-node jobs must set MEDICAL_REWARD_OPENAI_BASE_URL to a reachable OpenAI-compatible judge (vLLM)." >&2
        echo "Local on-head vLLM is only wired for single-node runs (GPU split: judge + Ray)." >&2
        exit 1
    fi
    if [[ "${N_GPUS_PER_NODE}" -lt 2 ]]; then
        echo "Local reward judge needs at least 2 GPUs on the node, or set MEDICAL_REWARD_OPENAI_BASE_URL." >&2
        exit 1
    fi
    if [[ -z "${RAY_HEAD_GPUS}" ]]; then
        RAY_HEAD_GPUS=""
        for ((i = 1; i < N_GPUS_PER_NODE; i++)); do
            RAY_HEAD_GPUS+="${RAY_HEAD_GPUS:+,}${i}"
        done
    fi
    HEAD_RAY_NUM_GPUS=$(echo "${RAY_HEAD_GPUS}" | awk -F, '{print NF}')
    TRAINER_N_GPUS_PER_NODE="${HEAD_RAY_NUM_GPUS}"
    start_local_vllm "${MEDICAL_REWARD_JUDGE_MODEL}"
    LOCAL_REWARD_JUDGE_STARTED=1
    export CUDA_VISIBLE_DEVICES="${RAY_HEAD_GPUS}"
    local _w
    for _w in $(seq 1 90); do
        if command -v curl >/dev/null 2>&1 && curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null; then
            echo "Reward vLLM is responding on port ${VLLM_PORT}."
            return 0
        fi
        sleep 2
    done
    echo "Warning: reward vLLM health check timed out; continuing anyway." >&2
}

cd "${TRAINING_ROOT}"

configure_local_reward_judge

norm_reward="${REWARD_FUNCTION,,}"
norm_reward="${norm_reward%.py}"
case "${norm_reward}" in
  medical)
    REWARD_FILE="medical.py"
    FORMAT_PROMPT="medical_format.jinja"
    ;;
  medical_vr)
    REWARD_FILE="medical_vr.py"
    FORMAT_PROMPT="medical_vr.jinja"
    ;;
  *)
    echo "REWARD_FUNCTION must be medical or medical_vr (got: ${REWARD_FUNCTION})" >&2
    exit 1
    ;;
esac

OBJECTIVE_U="$(echo "${OBJECTIVE}" | tr '[:lower:]' '[:upper:]')"
case "${OBJECTIVE_U}" in
  GRPO|DAPO) ;;
  *)
    echo "OBJECTIVE must be GRPO or DAPO (got: ${OBJECTIVE})" >&2
    exit 1
    ;;
esac

model_slug="$(basename "${MODEL_PATH}")"
model_slug="${model_slug//[^a-zA-Z0-9._-]/_}"
vr_suffix=""
if [[ "${norm_reward}" == "medical_vr" ]]; then
  vr_suffix="_vr"
fi
EXPERIMENT_NAME="${EXPERIMENT_NAME:-medix-r1_${model_slug}_${OBJECTIVE_U,,}${vr_suffix}}"

# Rename job in Slurm for easier squeue identification (requires running inside allocation).
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    scontrol update JobId="${SLURM_JOB_ID}" JobName="${norm_reward}-${model_slug}" || true
fi

SAVE_ROOT="${SAVE_ROOT:-./checkpoints}"
mkdir -p "${SAVE_ROOT}"
SAVE_CHECKPOINT_PATH="${SAVE_CHECKPOINT_PATH:-${SAVE_ROOT}/${EXPERIMENT_NAME}}"
VAL_FREQ="${VAL_FREQ:-5}"

REWARD_SPEC="./examples/reward_function/${REWARD_FILE}:compute_score"
FORMAT_PROMPT_PATH="./examples/format_prompt/${FORMAT_PROMPT}"

echo "Training root:  ${TRAINING_ROOT}"
echo "Model:          ${MODEL_PATH}"
echo "Reward:         ${REWARD_SPEC}"
echo "Format prompt:  ${FORMAT_PROMPT_PATH}"
echo "Objective:      ${OBJECTIVE_U}"
echo "Experiment:     ${EXPERIMENT_NAME}"
echo "Checkpoints:    ${SAVE_CHECKPOINT_PATH}"
echo "Nodes:          ${NUM_NODES}  head=${HEAD_NODE} (${HEAD_IP})"

COMMON_ARGS=(
  "config=examples/config.yaml"
  "data.train_files=MBZUAI/medix-rl-data@train"
  "data.val_files=MBZUAI/medix-rl-data@test"
  "data.max_prompt_length=4352"
  "data.max_response_length=4096"
  "data.format_prompt=${FORMAT_PROMPT_PATH}"
  "data.answer_key=solution"
  "data.image_key=image"
  "worker.actor.model.model_path=${MODEL_PATH}"
  "worker.reward.reward_function=${REWARD_SPEC}"
  "worker.rollout.max_num_batched_tokens=8448"
  "worker.rollout.gpu_memory_utilization=0.7"
  "algorithm.disable_kl=True"
  "trainer.experiment_name=${EXPERIMENT_NAME}"
  "trainer.total_epochs=2"
  "trainer.val_generations_to_log=15"
  "trainer.save_checkpoint_path=${SAVE_CHECKPOINT_PATH}"
  "trainer.n_gpus_per_node=${TRAINER_N_GPUS_PER_NODE}"
  "trainer.nnodes=${NUM_NODES}"
  "trainer.val_freq=${VAL_FREQ}"
)

# Tool calling is enabled via rollout config (no prompt template edits).
TOOL_ARGS=()
if [[ "${norm_reward}" == "medical_vr" ]]; then
  TOOL_ARGS+=(
    "worker.rollout.enable_tools=True"
    "worker.rollout.tool_names=[crop_image]"
    "worker.rollout.tool_max_rounds=2"
  )
fi

if [[ "${OBJECTIVE_U}" == "DAPO" ]]; then
  ALGO_ARGS=(
    "data.mini_rollout_batch_size=128"
    "worker.actor.clip_ratio_low=0.2"
    "worker.actor.clip_ratio_high=0.28"
    "algorithm.online_filtering=True"
  )
else
  ALGO_ARGS=()
fi

# shellcheck disable=2206
EXTRA_ARGS_ARRAY=( ${EXTRA_VERL_ARGS:-} )

# ---------------------------------------------------------------------------
# Ray cluster management
# ---------------------------------------------------------------------------

stop_ray_cluster() {
    echo "Stopping Ray cluster..."
    if [[ "${NUM_NODES}" -le 1 ]]; then
        ray stop --force >/dev/null 2>&1 || true
    else
        srun --overlap \
            --nodes="${NUM_NODES}" \
            --ntasks="${NUM_NODES}" \
            --ntasks-per-node=1 \
            --cpu-bind=none \
            bash -c "ray stop --force" >/dev/null 2>&1 || true
    fi
}

start_ray_cluster() {
    local ray_num_gpus="${N_GPUS_PER_NODE}"
    if [[ "${LOCAL_REWARD_JUDGE_STARTED:-0}" == "1" ]]; then
        ray_num_gpus="${HEAD_RAY_NUM_GPUS}"
    fi
    if [[ "${NUM_NODES}" -le 1 ]]; then
        echo "Single-node Ray: starting head on ${HEAD_IP}:${RAY_PORT} with ${ray_num_gpus} GPUs (visible: ${CUDA_VISIBLE_DEVICES:-unset})"
        VLLM_HOST_IP="${HEAD_IP}" \
            ray start \
            --head \
            --node-ip-address="${HEAD_IP}" \
            --port="${RAY_PORT}" \
            --num-gpus="${ray_num_gpus}" \
            --disable-usage-stats
        export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
    else
        export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
        echo "Multi-node Ray: ${NUM_NODES} nodes, head=${HEAD_NODE} (${HEAD_IP}), RAY_ADDRESS=${RAY_ADDRESS}"

        # Head node
        srun --nodes=1 --ntasks=1 \
            --nodelist="${HEAD_NODE}" \
            --gres="gpu:${N_GPUS_PER_NODE}" \
            --cpu-bind=none \
            bash -c "VLLM_HOST_IP=${HEAD_IP} ray start --block \
                --head \
                --node-ip-address=${HEAD_IP} \
                --port=${RAY_PORT} \
                --num-gpus=${N_GPUS_PER_NODE} \
                --disable-usage-stats" &

        # Worker nodes
        while IFS= read -r w; do
            wip="$(ray_slurm_node_ip "$w")"
            if [[ -z "$wip" ]]; then
                echo "Could not resolve IP for worker node ${w}" >&2
                exit 1
            fi
            srun --nodes=1 --ntasks=1 \
                --nodelist="${w}" \
                --gres="gpu:${N_GPUS_PER_NODE}" \
                --cpu-bind=none \
                bash -c "VLLM_HOST_IP=${wip} ray start --block \
                    --address=${HEAD_IP}:${RAY_PORT} \
                    --node-ip-address=${wip} \
                    --num-gpus=${N_GPUS_PER_NODE} \
                    --disable-usage-stats" &
        done < <(scontrol show hostnames "$SLURM_NODELIST" | tail -n +2)

        # Wait for cluster to form then verify
        echo "Waiting 30s for Ray cluster to form..."
        sleep 30
        srun --overlap --nodes=1 --ntasks=1 \
            --nodelist="${HEAD_NODE}" \
            --cpu-bind=none \
            bash -c "ray status"
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

echo "CURRENT WORKING DIRECTORY: $(pwd)"
ls -l /local/user
echo "$PATH"

# Local reward judge (if any) is configured in configure_local_reward_judge() before this section.
# Start Ray; trap ensures cleanup on exit/error.
start_ray_cluster
trap stop_ray_cluster EXIT

# Launch the VERL training driver on the head node.
# Ray distributes work across all nodes via RAY_ADDRESS.
echo "Launching VERL trainer (RAY_ADDRESS=${RAY_ADDRESS:-unset})..."
srun --overlap --nodes=1 --ntasks=1 \
    --nodelist="${HEAD_NODE}" \
    --cpu-bind=none \
    /lus/lfs1aip2/projects/u6gd/runtime/miniforge3/envs/medix-r1/bin/python \
    -m verl.trainer.main \
    "${COMMON_ARGS[@]}" \
    "${ALGO_ARGS[@]}" \
    "${TOOL_ARGS[@]}" \
    "${EXTRA_ARGS_ARRAY[@]}"
