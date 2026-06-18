#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=eval_ict_stapo
#SBATCH --output=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/eval_%j.out
#SBATCH --error=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/eval_%j.err
#
# STAPO-style evaluation of the ICT-GRPO trained actor.
# Mirrors the training environment exactly (same SIF, same env vars).
#
# Submit with:
#   sbatch submit_eval_stapo_style.sbatch
# Override the model dir on the command line:
#   sbatch --export=MODEL_DIR=/path/to/actor submit_eval_stapo_style.sbatch

set -euo pipefail

SIF=/home/xfengbk/verl_sif/verl_vllm085.sif
ICT_ROOT=/home/xfengbk/LZY/ict_full_package/ICT
SCRIPT_DIR="${ICT_ROOT}/eval"

MODEL_DIR="${MODEL_DIR:-/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_full/actor/global_step_200}"

# Apptainer lives in /cm/local/apps/ — not in default PATH on compute nodes.
export PATH="/cm/local/apps/apptainer/1.1.9/bin:${PATH}"
export APPTAINER_BINDPATH=/home/xfengbk

unset CUDA_VISIBLE_DEVICES

# Environment (mirrors the training scripts)
export NCCL_P2P_DISABLE=1
export VLLM_USE_V1=0
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${ICT_ROOT}:${PYTHONPATH:-}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUT_DIR="${SCRIPT_DIR}/results/${TIMESTAMP}"
mkdir -p "${OUT_DIR}"
mkdir -p "${SCRIPT_DIR}/logs"

echo "========================================"
echo "ICT-GRPO STAPO-style eval"
echo "Job ID:  ${SLURM_JOB_ID:-interactive}"
echo "Node:    ${SLURMD_NODENAME:-$(hostname)}"
echo "GPUs:    ${SLURM_JOB_GPUS:-1}"
echo "SIF:     ${SIF}"
echo "Model:   ${MODEL_DIR}"
echo "Out:     ${OUT_DIR}"
echo "Start:   $(date)"
echo "========================================"

# Run via the same SIF used during training, so transformers / torch / etc.
# versions match exactly.  HF_HUB_OFFLINE=1 is fine because the actor and
# tokenizer are local files.
apptainer exec --nv \
    --bind "${ICT_ROOT}:${ICT_ROOT}" \
    --bind "/home/xfengbk:/home/xfengbk" \
    --pwd "${SCRIPT_DIR}" \
    --env PYTHONPATH="${ICT_ROOT}:${PYTHONPATH}" \
    --env HF_HUB_OFFLINE=1 \
    --env TRANSFORMERS_OFFLINE=1 \
    --env TRANSFORMERS_NO_FLASH_ATTN=1 \
    --env TRANSFORMERS_NO_FLASH_ATTENTION_2=1 \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env PYTHONFAULTHANDLER=1 \
    --env TOKENIZERS_PARALLELISM=false \
    "${SIF}" \
    python3 -u "${SCRIPT_DIR}/test_stapo_style.py" \
        --model "${MODEL_DIR}" \
        --data_root "/home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data" \
        --output_dir "${OUT_DIR}" \
        --benchmarks aime2024 aime2025 amc23 math500 minerva olympiad \
        --decoding both \
        --n_rollouts_aime 4 \
        --n_rollouts_others 1 \
        --max_new_tokens 1024 \
        --dtype bf16

echo "========================================"
echo "End:   $(date)"
echo "Results: ${OUT_DIR}"
