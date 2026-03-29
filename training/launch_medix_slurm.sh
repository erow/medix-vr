#!/bin/bash
#SBATCH --job-name=medix-rl
#SBATCH --output=slurm/%x.%j.out
#SBATCH --error=slurm/%x.%j.err
#SBATCH --nodes=1
#SBATCH --gpus=4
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

  Multi-node Ray (Slurm): set #SBATCH --nodes=N (N>1) and match GPUs per node. The script
  starts a Ray cluster (head + workers) like the Isambard distributed inference tutorial,
  then runs the VERL driver with RAY_ADDRESS set. Optional: RAY_PORT (default 6379), and on
  Isambard-AI export LOAD_BRICS_NCCL=1 to module load brics/nccl before ray start.

Submit examples:
  sbatch --export=ALL,MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct,REWARD_FUNCTION=medical,OBJECTIVE=DAPO \
      training/launch_medix_slurm.sh

  # multi-node training
  export MODEL_PATH=... REWARD_FUNCTION=medical_vr OBJECTIVE=GRPO
  sbatch -n 2 -N 2 training/launch_medix_slurm.sh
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

export MEDICAL_REWARD_JUDGE_MODEL=${MEDICAL_REWARD_JUDGE_MODEL:-"Qwen/Qwen3-4B-Instruct-2507"}

BLOCKED=false
if [[ -z "${MEDICAL_REWARD_OPENAI_BASE_URL:-}" ]]; then
    echo "MEDICAL_REWARD_OPENAI_BASE_URL is not set. default to http://localhost:8085/v1"
    export FOREGROUND=1 
    srun --nodes=1 --ntasks=1  bash ./vllm_serve.sh $MEDICAL_REWARD_JUDGE_MODEL > ./vllm_serve.log 2>&1 &
    export MEDICAL_REWARD_OPENAI_BASE_URL="http://localhost:8085/v1"
    BLOCKED=true
    env | grep SLURM
    sleep 10
fi

# set distributed environment variables
# export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID

export SLURM_GPUS_PER_NODE=${SLURM_GPUS_PER_NODE:-$SLURM_GPUS_ON_NODE}
RAY_PORT="${RAY_PORT:-6379}"

# Slingshot / HSN naming first (Isambard-style), then hostname -I via srun on that node.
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

# Resolve coordinator address for multi-node (see Isambard Ray + NCCL guidance).
if [[ -n "${SLURM_NODELIST:-}" ]] && [[ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]]; then
  HEAD_NODE=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
  HEAD_IP="${HEAD_IP:-$(ray_slurm_node_ip "$HEAD_NODE")}"
  if [[ -z "$HEAD_IP" ]]; then
    echo "Could not resolve IP for head node ${HEAD_NODE}; export HEAD_IP before sbatch or fix DNS/hsn0 naming." >&2
    exit 1
  fi
fi

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
REWARD_FUNCTION="${REWARD_FUNCTION:-medical}"
OBJECTIVE="${OBJECTIVE:-GRPO}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-$SLURM_GPUS_PER_NODE}"

SCRIPT_DIR="/home/u6gd/jw02425.u6gd/MediX-R1/training"
TRAINING_ROOT="/home/u6gd/jw02425.u6gd/MediX-R1/training"
cd "${TRAINING_ROOT}"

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
  "worker.rollout.max_num_batched_tokens=16384"
  "algorithm.disable_kl=True"
  "trainer.experiment_name=${EXPERIMENT_NAME}"
  "trainer.total_epochs=2"
  "trainer.val_generations_to_log=15"
  "trainer.save_checkpoint_path=${SAVE_CHECKPOINT_PATH}"
  "trainer.n_gpus_per_node=${N_GPUS_PER_NODE}"
  "trainer.nnodes=${SLURM_JOB_NUM_NODES}"
  "trainer.val_freq=${VAL_FREQ}"
)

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

# define function to wait for vllm server to be running
slurm_node_for_job() {
    local jid="$1"
    squeue -j "${jid}" -h -o '%N' 2>/dev/null | head -1 | tr -d '[:space:]'
}

job_in_slurm() {
    local jid="$1"
    [ -n "$(squeue -j "${jid}" -h -o '%i' 2>/dev/null)" ]
}

job_is_running() {
    local jid="$1"
    local st
    st="$(squeue -j "${jid}" -h -o '%T' 2>/dev/null | head -1 || true)"
    [ "${st}" = "RUNNING" ]
}

stop_ray_cluster() {
    [[ "${SLURM_JOB_NUM_NODES:-1}" -le 1 ]] && return 0
    srun --overlap --nodes="${SLURM_JOB_NUM_NODES}" --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 \
        --cpu-bind=none bash -c "ray stop --force" >/dev/null 2>&1 || true
}

# Background srun + ray start --block keeps daemons alive (same idea as Isambard multi-node vLLM tutorial).
start_ray_cluster_multinode() {
    [[ "${LOAD_BRICS_NCCL:-0}" == "1" ]] && module load brics/nccl || true
    export RAY_ADDRESS="${HEAD_IP}:${RAY_PORT}"
    echo "Slurm nodes: ${SLURM_JOB_NUM_NODES}  head: ${HEAD_NODE}  RAY_ADDRESS: ${RAY_ADDRESS}"

    srun --nodes=1 --ntasks=1 --nodelist="${HEAD_NODE}" \
        --gres="gpu:${N_GPUS_PER_NODE}" \
        --cpu-bind=none \
        bash -c "export VLLM_HOST_IP=${HEAD_IP}; ray start --block --head --node-ip-address=${HEAD_IP} --port=${RAY_PORT} --num-gpus=${N_GPUS_PER_NODE} --disable-usage-stats" &

    local w wip
    for w in $(scontrol show hostnames "$SLURM_NODELIST" | tail -n +2); do
        wip="$(ray_slurm_node_ip "$w")"
        if [[ -z "$wip" ]]; then
            echo "Could not resolve IP for worker node ${w}" >&2
            exit 1
        fi
        srun --nodes=1 --ntasks=1 --nodelist="${w}" \
            --gres="gpu:${N_GPUS_PER_NODE}" \
            --cpu-bind=none \
            bash -c "export VLLM_HOST_IP=${wip}; ray start --block --address=${HEAD_IP}:${RAY_PORT} --node-ip-address=${wip} --num-gpus=${N_GPUS_PER_NODE} --disable-usage-stats" &
    done

    sleep 25
    srun --overlap --nodes=1 --ntasks=1 --nodelist="${HEAD_NODE}" --cpu-bind=none bash -c "ray status"
}


# shellcheck disable=2206

EXTRA_ARGS_ARRAY=( ${EXTRA_VERL_ARGS:-} )

echo CURRENT WORKING DIRECTORY: $(pwd)

ls -l /local/user
echo $PATH

if [[ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ]]; then
    trap stop_ray_cluster EXIT
    start_ray_cluster_multinode
    # Driver connects to RAY_ADDRESS; Ray workers already hold GPUs on all nodes.
    srun --overlap --nodes=1 --ntasks=1 --nodelist="${HEAD_NODE}"  python -m verl.trainer.main "${COMMON_ARGS[@]}" "${ALGO_ARGS[@]}" "${EXTRA_ARGS_ARRAY[@]}"
else
    
    srun --overlap --nodes=1 --ntasks=1 python -m verl.trainer.main "${COMMON_ARGS[@]}" "${ALGO_ARGS[@]}" "${EXTRA_ARGS_ARRAY[@]}"
fi