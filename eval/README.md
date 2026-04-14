# MediX-R1 Evaluation

Evaluation pipeline for medical LLM and VLM models. Supports response generation via vLLM, LLM-as-judge evaluation, and score aggregation.

## Setup

### 1. Create a conda environment

```bash
conda create -n medixr1_eval python=3.11 -y
conda activate medixr1_eval
```

### 2. Install uv and dependencies

```bash
pip install uv
uv pip install -r requirements.txt
uv pip install vllm==0.16.0
```

> **Note:** Pinning `vllm==0.16.0` is recommended for reproducibility. Latest versions should also work.

### 3. Configure credentials (MIMIC-CXR only)

If you plan to evaluate on MIMIC-CXR tasks (`mimic_cxr_report_generation`, `mimic_cxr_report_summarization`), create a `.env` file in the `eval/` directory with your [PhysioNet](https://physionet.org/) credentials:

```
PHYSIONET_UNAME=your_username
PHYSIONET_PWD=your_password
```

This is not required for any other tasks and can be skipped.

## Running the Evaluation

The pipeline has three phases that can be run independently or together: **generate**, **evaluate**, and **score**.

### Quick start (all phases at once)

```bash
bash eval.sh
```

or easy script on slurm

```bash
sbatch eval_slurm.sh Qwen/Qwen3.5-9B [options]
```


### Running phases individually

> **Note:** The examples below use `--num_workers 128`. Reduce this based on your machine's available CPU and memory (e.g. `--num_workers 8` for smaller machines).

#### Step 1: Generate responses

Starts a vLLM server with the candidate model, generates responses for each sample, and saves them to a JSONL file. Supports resuming -- already processed sample IDs are skipped automatically.

```bash
python eval.py \
    --model MBZUAI/MediX-R1-8B \
    --tasks all \
    --num_workers 128 \
    --generate true \
    --tensor_parallel_size 2
```

#### Step 2: Evaluate responses

Uses an LLM judge to score each response against the ground truth. Starts a vLLM server for the judge model. Also supports resuming.

```bash
python eval.py \
    --model MBZUAI/MediX-R1-8B \
    --eval_model Qwen/Qwen3-14B \
    --tasks all \
    --num_workers 128 \
    --evaluate true \
    --tensor_parallel_size 2
```

**Alternative: Use OpenRouter instead of self-hosting the judge model**

If you don't have enough GPU resources to run the judge model locally, you can use [Qwen3-14B via OpenRouter](https://openrouter.ai/qwen/qwen3-14b). Export your OpenRouter credentials before running:

```bash
export OPENROUTER_API_KEY=your_openrouter_key

python eval.py \
    --model MBZUAI/MediX-R1-8B \
    --eval_model qwen/qwen3-14b \
    --judge_server openrouter \
    --tasks all \
    --num_workers 128 \
    --evaluate true
```

**Alternative: Use an arbitrary OpenAI-compatible endpoint (no local vLLM / no GPU)**

If you have access to an OpenAI-compatible API (self-hosted or managed) you can run both **generation** and **judge** remotely by setting:

- `--candidate_server <base_url>` for generation
- `--judge_server <base_url>` for evaluation

Set your API key via `OPENAI_API_KEY` (recommended) or pass it as `--candidate_api_key` for generation.

Example (VLM tasks with crop tool):

```bash
export OPENAI_API_KEY=your_key

python eval.py \
    --model Qwen/Qwen3.5-9B \
    --tasks vlm \
    --num_workers 32 \
    --generate true \
    --use_crop_tool \
    --candidate_server http://host:port/v1 \
    --evaluate true \
    --eval_model Qwen/Qwen3.5-9B \
    --judge_server http://host:port/v1
```

#### Step 3: Aggregate scores

Computes per-task accuracy and prints a summary table. No GPU required.

```bash
python eval.py \
    --model MBZUAI/MediX-R1-8B \
    --tasks all \
    --score true
```

## Task Selection

Tasks are defined in `tasks.yaml` under two categories: `llm` and `vlm`.

| Selector | Description |
|---|---|
| `all` | Run all tasks |
| `llm` | Run all text-only tasks |
| `vlm` | Run all vision-language tasks |
| `<task_name>` | Run a specific task (e.g. `medqa`, `slake_vqa`) |

Multiple tasks can be specified: `--tasks medqa slake_vqa pmc_vqa`

### Available tasks

**LLM** (text-only): `mmlu_clinical_knowledge`, `mmlu_college_biology`, `mmlu_college_medicine`, `mmlu_medical_genetics`, `mmlu_professional_medicine`, `mmlu_anatomy`, `medmcqa`, `medqa`, `usmle_sa`, `pubmedqa`, `mimic_cxr_report_summarization`

**VLM** (vision-language): `slake_vqa`, `rad_vqa`, `path_vqa`, `pmc_vqa`, `pmc_vqa_hard`, `mimic_cxr_report_generation`

## Output Structure

```
results/
  <model_name>/
    <model_name><suffix>.jsonl            # Generated responses
    <model_name>-<judge_model_name><suffix>_eval.jsonl       # Evaluation results
    <model_name>-<judge_model_name><suffix>_score.txt        # Final score table
```

## CLI Reference

| Argument | Default | Description |
|---|---|---|
| `--tasks` | *(required)* | Tasks to run (see task selection above) |
| `--model` | `MBZUAI/MediX-R1-8B` | Candidate model for generation |
| `--eval_model` | `Qwen/Qwen3-14B` | Judge model for evaluation (supports OpenRouter as alternative) |
| `--config` | `tasks.yaml` | Path to dataset config file |
| `--output_dir` | `results` | Output directory |
| `--num_workers` | `1` | Parallel workers for generation/evaluation |
| `--tensor_parallel_size` | `1` | vLLM tensor parallelism (number of GPUs) |
| `--judge_server` | `local` | Judge server: `local` (vLLM) or `openrouter` |
| `--generate` | `false` | Run response generation phase |
| `--evaluate` | `false` | Run LLM judge evaluation phase |
| `--score` | `false` | Run score aggregation phase |
| `--use_crop_tool` | `false` | Use crop tool for VLM tasks |
| `--no-thinking` | `false` | Disable model thinking (Qwen-style) |
| `--suffix` | `''` | Suffix to add to the output file |

## Submitting Results

After evaluation completes, use `submit.sh` to package your results for submission to the leaderboard.

### Step 1: Generate the submission zip

```bash
bash submit.sh
```

This zips the entire `results/<model_name>/` directory. If MMMU-Medical results exist (`results/<model_name>-MMMU-Medical-val/`), they are included automatically.

### Step 2: Submit the zip

Upload the generated zip via the submission form:

> https://forms.gle/H9JaYyyQQFarMq6KA

You can also submit from the leaderboard page:

> https://medix.cvmbzuai.com/leaderboard

Project page: https://medix.cvmbzuai.com

### Submission zip structure

When extracted, the zip contains:

```
MediX_R1_8B/
├── MediX_R1_8B.jsonl                  # Generated responses
├── MediX_R1_8B_eval.jsonl             # Evaluation results
└── MediX_R1_8B_score.txt              # Final score table
MediX-R1-8B-MMMU-Medical-val/          # (included if present)
└── MMMU-Medical-val/
    ├── result.json
    ├── Basic_Medical_Science/
    │   ├── output_sample.json
    │   ├── parsed_output.json
    │   └── result.json
    ├── Clinical_Medicine/
    │   └── ...
    ├── Diagnostics_and_Laboratory_Medicine/
    │   └── ...
    ├── Pharmacy/
    │   └── ...
    └── Public_Health/
        └── ...
```
