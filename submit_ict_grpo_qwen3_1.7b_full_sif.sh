#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --job-name=ict_grpo_qwen3_1.7b_full
#SBATCH --output=/home/xfengbk/Xuanzhi/logs/ict_grpo_qwen3_1.7b_full_%j.out
#SBATCH --error=/home/xfengbk/Xuanzhi/logs/ict_grpo_qwen3_1.7b_full_%j.err
#SBATCH --exclusive

mkdir -p /home/xfengbk/Xuanzhi/logs

# ─────────────────────────────────────────────────────────────────────
# SIF + bind-mount approach
#
# Inside the sif: Python 3.10, torch 2.6.0+cu124, vllm 0.8.5.post1,
# ray 2.47.1 — exactly the version combination we need.  We bind-
# mount our ICT repo (which contains `verl` package + custom shim
# + main_ppo_grpo_only trainer) and add it to PYTHONPATH.
# ─────────────────────────────────────────────────────────────────────

SIF=/home/xfengbk/verl_sif/verl_vllm085.sif
ICT_ROOT=/home/xfengbk/LZY/ict_full_package/ICT
CONFIG_NAME=ppo_trainer_js_mask_qwen3_1.7b_math_v100_full

# Apptainer lives in /cm/local/apps/ — not in default PATH on compute nodes.
# Add it explicitly.
export PATH="/cm/local/apps/apptainer/1.1.9/bin:${PATH}"

export APPTAINER_BINDPATH=/home/xfengbk

unset CUDA_VISIBLE_DEVICES

# ─────────────────────────────────────────────────────────────────────
# Time-stamped log dir
# ─────────────────────────────────────────────────────────────────────
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR=/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_full
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/ict_grpo_full_${TIMESTAMP}.log"

# ─────────────────────────────────────────────────────────────────────
# Env vars — same as the smoke test
# ─────────────────────────────────────────────────────────────────────
export NCCL_P2P_DISABLE=1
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

# Add our ICT repo (which contains the `verl` package) to PYTHONPATH
# BEFORE vllm/ray site-packages, so that `verl` and the vllm shim
# resolve to OUR version.
export PYTHONPATH="${ICT_ROOT}:${PYTHONPATH:-}"

echo "========================================"
echo "ICT-GRPO FULL RUN — Qwen3-1.7B-SFT / JS Mask / MATH (H800)"
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURMD_NODENAME"
echo "GPUs:    $SLURM_JOB_GPUS"
echo "SIF:     ${SIF}"
echo "Config:  ${CONFIG_NAME}"
echo "Steps:   500 (ICT-mask warmup: 100 steps)"
echo "Log:     ${LOG_FILE}"
echo "Start:   $(date)"
echo "========================================"

# ─────────────────────────────────────────────────────────────────────
# Launch via apptainer --nv
# ─────────────────────────────────────────────────────────────────────
apptainer exec --nv \
    --bind "${ICT_ROOT}:${ICT_ROOT}" \
    --bind "/home/xfengbk:/home/xfengbk" \
    --pwd "${ICT_ROOT}" \
    --env PYTHONPATH="${ICT_ROOT}:${PYTHONPATH}" \
    --env NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE} \
    --env VLLM_USE_V1=${VLLM_USE_V1} \
    --env TRANSFORMERS_ATTN_IMPLEMENTATION=${TRANSFORMERS_ATTN_IMPLEMENTATION} \
    --env TRANSFORMERS_NO_FLASH_ATTN=${TRANSFORMERS_NO_FLASH_ATTN} \
    --env TRANSFORMERS_NO_FLASH_ATTENTION_2=${TRANSFORMERS_NO_FLASH_ATTENTION_2} \
    --env RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=${RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO} \
    --env VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD} \
    --env HF_HUB_OFFLINE=${HF_HUB_OFFLINE} \
    --env TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE} \
    --env PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF} \
    --env PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER} \
    --env HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR} \
    --env TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM} \
    "${SIF}" \
    python3 -u -m verl.trainer.main_ppo_grpo_only \
        --config-path=config \
        --config-name="${CONFIG_NAME}" \
        2>&1 | tee "${LOG_FILE}"

echo "========================================"
echo "End: $(date)"
echo "Training complete!"
echo "Log: ${LOG_FILE}"
