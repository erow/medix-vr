#!/bin/bash
#SBATCH --job-name=medix-eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --time=24:00:00
#SBATCH --exclusive
#SBATCH --error=slurm/%x.%j.err
#SBATCH --output=slurm/%x.%j.out

#
# Full eval pipeline (generate + evaluate + score), matching eval.sh.
#
# Usage (recommended: submit from this directory so Slurm .out/.err and relative results/ match eval/):
#   cd /path/to/MediX-R1/eval
#   sbatch eval_slurm.sh <model_path>
#
# From the repo root, pin the job cwd so logs and results still go under eval/:
#   sbatch --chdir=/path/to/MediX-R1/eval /path/to/MediX-R1/eval/eval_slurm.sh <model_path>
#
# model_path: Hugging Face repo id (e.g. MBZUAI/MediX-R1-8B) or local checkpoint directory.
#
# If your site does not forward argv to the batch script, set MODEL_PATH and call with no args:
#   MODEL_PATH=/path/to/checkpoint sbatch eval_slurm.sh
#
# Optional env (same semantics as eval.sh):
#   OPENROUTER_API_KEY  If set with JUDGE_SERVER=openrouter, use OpenRouter for the judge.
#   JUDGE_SERVER       local (default) | openrouter
#   NUM_WORKERS        Parallel workers (default: 128)

set -euo pipefail

# Slurm executes a *copy* of this script under /var/spool/slurmd/job*/, so BASH_SOURCE[0]
# does not point at the repo. Prefer the directory sbatch was invoked from, then sensible fallbacks.
resolve_eval_dir() {
  local candidate here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  for candidate in "${SLURM_SUBMIT_DIR:-}" "${SLURM_SUBMIT_DIR:-}/eval" "${here}"; do
    [[ -z "${candidate}" ]] && continue
    [[ -f "${candidate}/eval.py" ]] && { printf '%s' "${candidate}"; return 0; }
  done
  return 1
}

if ! SCRIPT_DIR="$(resolve_eval_dir)"; then
  echo "Could not find eval/ (eval.py). Submit from MediX-R1/eval, e.g.:" >&2
  echo "  cd .../MediX-R1/eval && sbatch eval_slurm.sh <model_path>" >&2
  echo "Or: sbatch --chdir=.../MediX-R1/eval .../eval_slurm.sh <model_path>" >&2
  exit 1
fi
cd "$SCRIPT_DIR"

MODEL="${1:-${MODEL_PATH:-}}"
if [[ -z "${MODEL}" ]]; then
  echo "Usage: sbatch eval_slurm.sh <model_path>" >&2
  echo "  or:  MODEL_PATH=<model_path> sbatch eval_slurm.sh" >&2
  exit 1
fi

if [[ -f .env ]]; then
  # shellcheck source=/dev/null
  source .env
  export PHYSIONET_UNAME
  export PHYSIONET_PWD
fi

module load cuda/12.6
module load gcc-native/12.3
# shellcheck source=/dev/null
source /lus/lfs1aip2/projects/u6gd/runtime/miniforge3/bin/activate \
  /lus/lfs1aip2/projects/u6gd/runtime/miniforge3/envs/medix-r1

export PYTHONUNBUFFERED=1
export HF_HUB_READ_TIMEOUT=600
export HF_HUB_CONNECTION_TIMEOUT=1200

export SLURM_GPUS_PER_NODE=${SLURM_GPUS_PER_NODE:-$SLURM_GPUS_ON_NODE}
export OMP_NUM_THREADS=$((${SLURM_CPUS_ON_NODE:-72} / ${SLURM_GPUS_PER_NODE}))

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1

JUDGE_SERVER="${JUDGE_SERVER:-local}"
NUM_WORKERS="${NUM_WORKERS:-128}"

set -x
python eval.py \
  --model "${MODEL}" \
  --tasks all \
  --num_workers "${NUM_WORKERS}" \
  --generate true \
  --evaluate true \
  --score true \
  --tensor_parallel_size ${SLURM_GPUS_PER_NODE} \
  --judge_server "${JUDGE_SERVER}"

status=$?
set +x

if [[ ${status} -ne 0 ]]; then
  echo "" >&2
  echo "Evaluation failed (exit ${status}). See stderr above." >&2
  exit "${status}"
fi

MODEL_UNDERSCORED=$(echo "${MODEL}" | sed 's|.*/||' | sed 's/[^a-zA-Z0-9]/_/g')
BASE_ZIP_NAME="${MODEL_UNDERSCORED}_submission"
SUBMISSION_ID=$(echo -n "${BASE_ZIP_NAME}" | md5sum | cut -c1-8)
ZIP_PATH="results/${SUBMISSION_ID}_${BASE_ZIP_NAME}.zip"

echo ""
echo "================================================"
echo "Evaluation complete!"
echo ""
echo "Model: ${MODEL}"
echo ""
echo "To submit results for leaderboard verification:"
echo "  bash submit.sh \"${MODEL}\""
echo "  Upload: ${ZIP_PATH}"
echo "  Form: https://forms.gle/H9JaYyyQQFarMq6KA"
echo "================================================"
