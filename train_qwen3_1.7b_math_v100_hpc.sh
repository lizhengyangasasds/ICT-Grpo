#!/bin/bash
# JS Divergence Mask Training Script for Qwen3-1.7B on V100
# Adapted for HKUST HPC Cluster - 2026-06-09

set -euo pipefail

# ============================================================
# 模块加载 (HPC集群)
# ============================================================
echo "Loading HPC modules..."
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2

# 初始化 conda
CONDA_BASE="/cm/shared/apps/Anaconda3/2023.09-0"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate ict_env

# ============================================================
# 配置
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_NAME="${1:-ppo_trainer_js_mask_qwen3_1.7b_math_v100}"

# 日志目录
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_run1"
mkdir -p "${LOG_DIR}"

echo "========================================================"
echo "JS Divergence Mask Training - Qwen3-1.7B on MATH (V100)"
echo "Config: ${CONFIG_NAME}.yaml"
echo "Log: ${LOG_DIR}/training_${TIMESTAMP}.log"
echo "Start: $(date)"
echo "========================================================"

# ============================================================
# CUDA 环境变量
# ============================================================
export CUDA_HOME="/cm/shared/apps/cuda12.2/toolkit/12.2.2"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}:${CUDA_HOME}/extras/CUPTI/lib64"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# V100 兼容性设置
export NCCL_P2P_DISABLE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1

# 离线模式 (模型已在本地缓存)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# CUDA 内存管理
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

# ============================================================
# 运行训练
# ============================================================
cd "${SCRIPT_DIR}"

echo "CUDA_HOME: ${CUDA_HOME}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "Starting training..."

python3 -u -m verl.trainer.main_ppo_grpo_only \
    --config-path=config \
    --config-name="${CONFIG_NAME}" \
    2>&1 | tee "${LOG_DIR}/training_${TIMESTAMP}.log"

echo "========================================================"
echo "End: $(date)"
echo "Training complete!"
