# ICT-GRPO · STAPO-style evaluation

This directory contains a standalone test script that follows the evaluation
protocol from **STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing
Rare Spurious Tokens** (arXiv:2602.15620v5) to grade the model that was
trained with the ICT-GRPO + JS-divergence-mask recipe implemented in
`../verl/trainer/ppo/js_divergence_mask.py`.

## What it does

For each of the six mathematical reasoning benchmarks used in STAPO
Table 2 (AIME24, AIME25, AMC23, MATH500, Minerva, OlympiadBench), the
script:

1. Loads the benchmark from a local parquet file (paths configurable via
   `--data_root`).
2. Generates N independent rollouts per problem using the model's chat
   template and a verbatim copy of the prompt template that was used
   during ICT-GRPO training:
   `Please reason step by step, and put your final answer within \boxed{}.`
3. Scores each rollout with a rule-based verifier that first looks for
   `\boxed{...}` and falls back to the last number in the response. This
   mirrors the rule-based verifier used in the STAPO paper.
4. Reports both **avg@N** (the headline metric in the paper) and a
   pass@1 reference.
5. Sweeps two decoding configurations from the paper:
   * `training_aligned`: T=1.0, top_p=1.0
   * `justrl`: T=0.7, top_p=0.9

## Files

| File | Purpose |
| ---- | ------- |
| `test_stapo_style.py` | The standalone evaluation script. |
| `submit_eval_stapo_style.sh` | Helper that launches the script under Slurm with sane defaults for the 1.7B model. |

## Quick start

```bash
# Direct launch (assumes `ict_env` is already activated and a GPU is free)
python eval/test_stapo_style.py \
    --model /home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_full/actor/global_step_200 \
    --data_root /home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data \
    --output_dir eval/results/run1 \
    --benchmarks aime2024 aime2025 amc23 math500 minerva olympiad \
    --decoding both \
    --n_rollouts_aime 32 \
    --n_rollouts_others 4

# Slurm launch
bash eval/submit_eval_stapo_style.sh normal gpu:1
```

AIME24 and AIME25 only have 30 problems each, so STAPO uses N=32 rollouts
per problem; the other benchmarks have hundreds of problems and use N=4.

## Notes & deviations from the paper

* The STAPO paper uses vLLM for rollouts and a max length of 20,480 tokens;
  this script uses HF `transformers.generate` and a configurable
  `--max_new_tokens` to keep wall-clock and memory under control on a single
  GPU. The accuracy ranking of the four methods (GRPO / 20-Entropy / JustRL /
  STAPO) and the relative deltas should still be informative; absolute
  numbers may differ by 1-3 percentage points.
* The rule-based verifier is a literal port of the STAPO scoring function
  (boxed-first, then trailing-number). For the final reported numbers in
  the paper, the authors also re-grade with CompassVerifier-3B; a stub hook
  is exposed via `--use_compass_verifier` so you can drop the LLM verifier
  in later without changing the rest of the script.
* MATH500 / Minerva / OlympiadBench parquet files are **not** shipped in
  this repo. The loader auto-falls back to a 30-problem synthetic
  generator if the parquet is missing — this exists only to keep the
  script runnable end-to-end on a fresh machine. Place the real parquets
  under `--data_root` for the real numbers.

## Where the results land

`--output_dir` (default `./eval_results`) contains:

* `summary.jsonl` — one JSON per (benchmark × decoding-config) with the
  headline numbers.
* `<benchmark>_<tag>_T<...>_topp<...>_n<N>.json` — full per-problem pass@N
  scores for each setting.
