#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --job-name=js_mask_qwen3_1.7b_math
#SBATCH --output=/home/xfengbk/Xuanzhi/logs/js_mask_qwen3_1.7b_%j.out
#SBATCH --error=/home/xfengbk/Xuanzhi/logs/js_mask_qwen3_1.7b_%j.err
#SBATCH --exclusive

# 创建日志目录
mkdir -p /home/xfengbk/Xuanzhi/logs

# ict_env Python (no conda activation needed)
CONDA_ENV=/home/xfengbk/.conda/envs/ict_env
export PATH="${CONDA_ENV}/bin:$PATH"
export LD_LIBRARY_PATH="${CONDA_ENV}/lib:$LD_LIBRARY_PATH"

# 配置
SCRIPT_DIR="/home/xfengbk/LZY/ict_full_package/ICT"
CONFIG_NAME="ppo_trainer_js_mask_qwen3_1.7b_math_v100"

# 日志
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100"
mkdir -p "${LOG_DIR}"

# CUDA 配置 - V100 32GB
unset CUDA_VISIBLE_DEVICES
export CUDA_HOME="${CONDA_ENV}"

# V100 兼容性设置
export NCCL_P2P_DISABLE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1

# vLLM 配置
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# 离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# CUDA 内存管理
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

# 打印任务信息
echo "========================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPUs: $SLURM_JOB_GPUS"
echo "Config: ${CONFIG_NAME}"
echo "Log: ${LOG_DIR}/training_${TIMESTAMP}.log"
echo "========================================"

cd "${SCRIPT_DIR}"

# 运行训练
"${CONDA_ENV}"/bin/python3 -u -m verl.trainer.main_ppo_grpo_only \
    --config-path=config \
    --config-name="${CONFIG_NAME}" \
    2>&1 | tee "${LOG_DIR}/training_${TIMESTAMP}.log"
