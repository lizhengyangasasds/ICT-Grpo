#!/bin/bash
# JS Divergence Mask Training Script for Qwen3-1.7B on V100
# Based on train_js_mask_1.5b_math_v100.sh

set -euo pipefail

# 尝试激活conda环境（如果存在）
if [ -f "/home/user/anaconda3/etc/profile.d/conda.sh" ]; then
    source /home/user/anaconda3/etc/profile.d/conda.sh
    conda activate trl 2>/dev/null || true
elif [ -f "/home/anaconda3/etc/profile.d/conda.sh" ]; then
    source /home/anaconda3/etc/profile.d/conda.sh
    conda activate trl 2>/dev/null || true
fi

# 配置
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_NAME="${1:-ppo_trainer_js_mask_qwen3_1.7b_math_v100}"

# 日志
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/home/user/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_run1"
mkdir -p "${LOG_DIR}"

echo "========================================================"
echo "JS Divergence Mask Training - Qwen3-1.7B on MATH (V100)"
echo "Config: ${CONFIG_NAME}.yaml"
echo "Log: ${LOG_DIR}/training_${TIMESTAMP}.log"
echo "Start: $(date)"
echo "========================================================"

# CUDA配置 - 使用GPU 0,1,2,3 (V100 32GB)
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0,1,2,3

# V100兼容性设置
export NCCL_P2P_DISABLE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1

# 离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# CUDA内存管理
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

cd "${SCRIPT_DIR}"

echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Starting training..."

python3 -u -m verl.trainer.main_ppo_grpo_only \
    --config-path=config \
    --config-name="${CONFIG_NAME}" \
    2>&1 | tee "${LOG_DIR}/training_${TIMESTAMP}.log"

echo "========================================================"
echo "End: $(date)"
echo "Training complete!"
