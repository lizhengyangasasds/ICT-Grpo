#!/bin/bash
# JS Divergence Mask Training Script
# 基于ICT框架，使用JS散度掩码机制进行训练
#
# 使用方法:
#   bash train_js_mask_1.5b_math.sh [config_file]

set -euo pipefail

# 激活conda环境
source /home/anaconda3/etc/profile.d/conda.sh
conda activate trl

# 配置路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_NAME="${1:-ppo_trainer_js_mask_1.5b_math}"

# 日志配置
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/home/user/Xuanzhi/checkpoints/js_mask_1.5b_math_${TIMESTAMP}"
mkdir -p "$LOG_DIR"

echo "=========================================="
echo "JS Divergence Mask Training"
echo "=========================================="
echo "Config: ${CONFIG_NAME}"
echo "Log file: ${LOG_DIR}/training_${TIMESTAMP}.log"
echo "Timestamp: ${TIMESTAMP}"
echo ""

# 环境变量配置
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN

# V100 compatibility
export NCCL_P2P_DISABLE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1

# 离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# CUDA memory
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1

# Python path
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

# 计算相关配置
N_GPUS=${N_GPUS:-4}
N_NODES=${N_NODES:-1}

# 切换到项目目录
cd "${SCRIPT_DIR}"

# 启动训练
echo "Starting training..."
echo "Command: python -m verl.trainer.main_ppo \\"
echo "  --config-path=config \\"
echo "  --config-name=${CONFIG_NAME}"

python3 -u -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name="${CONFIG_NAME}" \
    2>&1 | tee "${LOG_DIR}/training_${TIMESTAMP}.log"

echo ""
echo "=========================================="
echo "Training completed!"
echo "Log file: ${LOG_DIR}/training_${TIMESTAMP}.log"
echo "Checkpoints: ${LOG_DIR}"
echo "=========================================="
