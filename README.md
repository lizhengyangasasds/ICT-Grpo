# ICT-GRPO

GRPO training pipeline for Qwen3-1.7B on math reasoning, built on top of
[verl](https://github.com/volcengine/verl) and [TinyZero](https://github.com/Jiayi-Pan/TinyZero).

## Layout

- `verl/` – fork of the verl RL framework with ICT-related trainer patches.
- `eval/` – evaluation harness and Slurm scripts for AIME / AMC / MATH500 /
  Minerva / Olympiad benchmarks.
- `tools/` – utility scripts (data prep, diagnostics, tokenizers).
- `scripts_sif/` – helper scripts used when running inside the apptainer SIF.
- `train_*.sh`, `submit_*.sh` – main training entry points and Slurm submission
  scripts.

## Reproducing

1. Build / pull the apptainer image (see `verl_sif/` outside this repo).
2. Submit training with one of the `submit_*.sh` scripts, e.g.
   `bash submit_ict_grpo_qwen3_1.7b_full_sif.sh`.
3. Evaluate a checkpoint with `eval/test_stapo_style.py`.

## Checkpoints

Model weights are intentionally excluded from this repository; see the parent
project for paths like
`/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_full/`.