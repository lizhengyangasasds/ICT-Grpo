#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --job-name=debug_5step_qwen3_1.7b
#SBATCH --output=/home/xfengbk/Xuanzhi/logs/debug_5step_qwen3_1.7b_%j.out
#SBATCH --error=/home/xfengbk/Xuanzhi/logs/debug_5step_qwen3_1.7b_%j.err
#SBATCH --exclusive

mkdir -p /home/xfengbk/Xuanzhi/logs

# ict_env Python — direct PATH instead of `conda activate` (more robust).
CONDA_ENV=/home/xfengbk/.conda/envs/ict_env
export PATH="${CONDA_ENV}/bin:$PATH"
export LD_LIBRARY_PATH="${CONDA_ENV}/lib:${LD_LIBRARY_PATH:-}"

SCRIPT_DIR="/home/xfengbk/LZY/ict_full_package/ICT"
CONFIG_NAME="ppo_trainer_js_mask_qwen3_1.7b_math_v100"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/debug_5step_${TIMESTAMP}.log"

unset CUDA_VISIBLE_DEVICES
export CUDA_HOME="${CONDA_ENV}"

export NCCL_P2P_DISABLE=1
# vLLM 0.8.5: keep the V1 engine on (gives us the public
# model.load_weights() API our minimal shim relies on).  The old
# VLLM_ATTENTION_BACKEND=XFORMERS would force the V0 engine and break
# the shim.
# UPDATE: V1 engine does not support module=nn.Module init path.
# Force V0 engine so verl can pass the FSDP module directly.
export VLLM_USE_V1=0
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

echo "========================================"
echo "DEBUG 5-STEP RUN — Qwen3-1.7B / JS Mask / MATH (V100)"
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURMD_NODENAME"
echo "GPUs:    $SLURM_JOB_GPUS"
echo "Config:  ${CONFIG_NAME}"
echo "Log:     ${LOG_FILE}"
echo "Start:   $(date)"
echo "Python:  $(python --version 2>&1)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>&1)"
echo "========================================"

cd "${SCRIPT_DIR}"

"${CONDA_ENV}"/bin/python3 -u -m verl.trainer.main_ppo_grpo_only \
    --config-path=config \
    --config-name="${CONFIG_NAME}" \
    2>&1 | tee "${LOG_FILE}"

echo "========================================"
echo "End: $(date)"
echo "Training complete!"
echo "Log: ${LOG_FILE}"
