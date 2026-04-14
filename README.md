# MediX-VR: Open-Ended Medical Visual Reasoning

This repository contains the code for the MediX-VR project. Our repo is based on the [MediX-R1](https://github.com/mbzuai-oryx/MediX-R1).

## Changes

- We upgrade the base model from Qwen3-VL-8B-Instruct to Qwen3.5: Qwen/Qwen3.5-27B, Qwen/Qwen3.5-9B.
- We use visual reasoning reward function in `training/examples/reward_function/medix_vr.py`.


## Visual Reasoning




## Setup

```bash
conda create -n medix-vr python=3.11 -y
conda activate medix-vr
pip install -r requirements.txt
```

## Training

```bash
sbatch training/launch_medix_n1.sh
```

## Evaluation

```bash
sbatch eval/launch_slurm.sh <model_path>
```

