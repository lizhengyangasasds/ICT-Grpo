#!/bin/bash
# Debug smoke-test: 5-step PPO/GRPO run for Qwen3-1.7B (V100, 8 GPU).
# Verifies end-to-end pipeline after the chat-template fix in
# verl/utils/dataset/rl_dataset.py.
#
# Usage:
#   sbatch run_debug_5step_qwen3_1.7b.sh
# or run interactively on an already-allocated GPU node:
#   bash run_debug_5step_qwen3_1.7b.sh
#
# Output:
#   /home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100/debug_5step_<TS>.log

set -euo pipefail

echo "Loading HPC modules..."
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2

CONDA_BASE="/cm/shared/apps/Anaconda3/2023.09-0"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate ict_env

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_NAME="${1:-ppo_trainer_js_mask_qwen3_1.7b_math_v100}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/debug_5step_${TIMESTAMP}.log"

echo "========================================================"
echo "DEBUG 5-STEP RUN - Qwen3-1.7B / JS Mask / MATH (V100)"
echo "Config: ${CONFIG_NAME}.yaml"
echo "Log:    ${LOG_FILE}"
echo "Start:  $(date)"
echo "========================================================"

export CUDA_HOME="/cm/shared/apps/cuda12.2/toolkit/12.2.2"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}:${CUDA_HOME}/extras/CUPTI/lib64"
# Same 8-GPU layout as the production script.
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# V100 compatibility (matches train_qwen3_1.7b_math_v100_hpc.sh).
export NCCL_P2P_DISABLE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1

# Model is in the local HF cache (set in train_*.sh).
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

cd "${SCRIPT_DIR}"

echo "CUDA_HOME:              ${CUDA_HOME}"
echo "CUDA_VISIBLE_DEVICES:   ${CUDA_VISIBLE_DEVICES}"
echo "Python:                 $(python --version)"
echo "PyTorch:                $(python -c 'import torch; print(torch.__version__)')"
echo "HF cache:               ${HF_HOME:-$HOME/.cache/huggingface}"
echo "Starting training..."

python3 -u -m verl.trainer.main_ppo_grpo_only \
    --config-path=config \
    --config-name="${CONFIG_NAME}" \
    2>&1 | tee "${LOG_FILE}"

echo "========================================================"
echo "End: $(date)"
echo "Training complete!"
echo "Log: ${LOG_FILE}"
