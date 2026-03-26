# MediX-R1: Training Code

Training code for the MediX-R1 series of medical VLMs using composite reinforcement rewards.

## Models

| Config | Algorithm | Script |
|--------|-----------|--------|
| MediX-R1 2B | DAPO | `examples/medix-r1_2b_dapo.sh` |
| MediX-R1 7B | GRPO | `examples/medix-r1_7b_grpo.sh` |
| MediX-R1 8B | DAPO | `examples/medix-r1_8b_dapo.sh` |
| MediX-R1 8B | GRPO | `examples/medix-r1_8b_grpo.sh` |
| MediX-R1 30B | DAPO | `examples/medix-r1_30b_dapo.sh` |

## Dataset

Training and evaluation use the [MBZUAI/medix-rl-data](https://huggingface.co/datasets/MBZUAI/medix-rl-data) dataset, which contains medical VQA samples with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `image` | Sequence[Image] | Medical image(s) for the question |
| `problem` | string | The medical question |
| `solution` | string | Ground truth answer |

The dataset has two splits:
- **train**: 51.3k samples
- **test**: 2.45k samples


## Installation

### Option 1: Docker

```bash
docker pull hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
docker run -it --ipc=host --gpus=all hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
```

If your environment does not support Docker, you can use **Apptainer**:

```bash
apptainer pull easyr1.sif docker://hiyouga/verl:ngc-th2.8.0-cu12.9-vllm0.11.0
apptainer shell --nv --cleanenv --bind /mnt/your_dir:/mnt/your_dir easyr1.sif
```

### Option 2: Pip Install

```bash
git clone https://github.com/mbzuai-oryx/MediX-R1.git
cd MediX-R1/training
pip install -e .
# flash-attn's build imports torch; pip's default isolated build env hides it — install explicitly:
# You need the CUDA toolkit (nvcc) and CUDA_HOME; see note below.
MAX_JOBS=20 pip install "flash-attn>=2.4.3" --no-build-isolation
```

**`CUDA_HOME` (required to compile flash-attn):** If you see `OSError: CUDA_HOME environment variable is not set`, load your site’s CUDA module and export the toolkit root before `pip install flash-attn`, for example:

```bash
# HPC: use your center’s module name/version (must match your PyTorch/CUDA stack when possible).
module load cuda/12.6   # or: module load cudatoolkit/12.6
export CUDA_HOME="${CUDA_HOME:-${CUDA_PATH:-$(dirname "$(dirname "$(command -v nvcc)")")}}"
command -v nvcc >/dev/null && echo "CUDA_HOME=$CUDA_HOME" || echo "nvcc not found — load a CUDA toolkit module"
```

If `nvcc` is never on `PATH`, install or module-load a **full CUDA toolkit**, not only the GPU driver.

**Host C++ compiler (GCC ≥ 9):** If the build fails with `#error "You're trying to build PyTorch with a too old version of GCC. We need GCC 9 or later."`, `nvcc` is picking a **too-old g++** (common with Conda’s `compiler_compat` wrappers or a default system GCC on HPC). Before `pip install flash-attn`:

```bash
# Prefer a modern GCC from your site, then point nvcc at it:
module avail gcc
module load gcc-native/12.3   # or gcc/13 — use whatever your center documents
g++ --version        # should be 9 or newer

export CC="$(command -v gcc)"
export CXX="$(command -v g++)"
export CUDAHOSTCXX="$CXX"   # tells nvcc which host compiler to use
```

If you still see the same error, check that `c++` / `g++` on `PATH` is that module (not an old `/usr/bin/g++`). An **`HTTP Error 404`** near the end of the log is often a **secondary** message after `ninja` already failed; fix the compiler first.

On **aarch64** (Grace/ARM) clusters, you often **build flash-attn from source** because manylinux wheels target x86_64; the NVIDIA HPC SDK `nvcc` must still use a **supported host GCC** (9+) via `CUDAHOSTCXX` as above. If you see `Could not open input file ... tmpxft_...`, try a local temp dir: `export TMPDIR="$(pwd)/.tmp_flash_attn_build" && mkdir -p "$TMPDIR"`.

### Software Requirements

- Python 3.9+
- transformers>=4.54.0
- flash-attn>=2.4.3
- vllm>=0.8.3


## Training

### Step 1: Start the vLLM reward server

The LLM-based reward function calls a vLLM server to judge answer correctness. Start it **before** training:

```bash
bash vllm_serve.sh
```

Edit `vllm_serve.sh` to configure the model, GPU IDs, port, and other settings. The default serves `Qwen/Qwen3-4B-Instruct-2507` on port 8085.

Make sure the model name and port in `vllm_serve.sh` match those in `examples/reward_function/medical.py`'s `chat_with_vllm()` function.

### Step 2: Start training

Edit `run_train.sh` to select which training config to run, then:

```bash
bash run_train.sh
```

Or run a specific config directly:

```bash
bash examples/medix-r1_8b_dapo.sh
```

### Step 3: Merge checkpoint

After training, merge the FSDP sharded checkpoint into a HuggingFace-compatible model:

```bash
bash merge_model.sh
```

Edit `merge_model.sh` to point `--local_dir` to your checkpoint's actor directory.

## Acknowledgements

Built on top of [EasyR1](https://github.com/hiyouga/EasyR1), which is a fork of [veRL](https://github.com/volcengine/verl).
