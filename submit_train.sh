#!/bin/bash
#SBATCH --job-name=js_mask_qwen3_1.7b_dapo
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --time=24:00:00
#SBATCH --output=/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_run1/slurm-%j.out
#SBATCH --error=/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_run1/slurm-%j.err

set -euo pipefail

# ============================================================
# 模块加载
# ============================================================
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2

CONDA_BASE="/cm/shared/apps/Anaconda3/2023.09-0"
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate ict_env

# ============================================================
# 环境变量
# ============================================================
export CUDA_HOME="/cm/shared/apps/cuda12.2/toolkit/12.2.2"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}:${CUDA_HOME}/extras/CUPTI/lib64"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export NCCL_P2P_DISABLE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false

SCRIPT_DIR="/home/xfengbk/LZY/ict_full_package/ICT"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

# ============================================================
# 输出环境信息
# ============================================================
echo "========================================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "GPUs: ${SLURM_JOB_GPUS}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
echo "Python: $(python --version)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA: $(python -c 'import torch; print(torch.version.cuda)')"
echo "========================================================"

# ============================================================
# 运行训练
# ============================================================
cd "${SCRIPT_DIR}"

python3 -u -m verl.trainer.main_ppo_grpo_only \
    --config-path=config \
    --config-name=ppo_trainer_js_mask_qwen3_1.7b_math_v100 \
    2>&1

echo "========================================================"
echo "Job ${SLURM_JOB_ID} finished at $(date)"
