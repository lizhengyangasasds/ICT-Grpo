#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --job-name=ict_grpo_resume
#SBATCH --output=/home/xfengbk/Xuanzhi/logs/ict_grpo_resume_%j.out
#SBATCH --error=/home/xfengbk/Xuanzhi/logs/ict_grpo_resume_%j.err
#SBATCH --exclusive

mkdir -p /home/xfengbk/Xuanzhi/logs

# ─────────────────────────────────────────────────────────────────────
# RESUME from job 454411 / global_step_100.
#
# Job 454411 (full 500-step ICT-GRPO run) crashed at step 113 on an
# AssertionError in verl/utils/seqlen_balancing.py when all sequences
# in a batch were very short.  The seqlen_balancing.py code has been
# patched in this repo to clip num_micro_batches to len(seq_len_effective)
# in that case.
#
# Strategy:
#   - Load weights from global_step_100/ as the new starting point.
#   - Fresh AdamW optimizer + lr schedule (lr=1e-6, constant warmup=1).
#     This is a known trade-off: we lose optimizer momentum from the
#     first 100 steps, but the model state is preserved and the
#     absolute lr is so small (1e-6) that the impact is minimal.
#   - Set js_mask.warmup_steps=0 to skip the second 100-step warmup
#     (we already paid that cost in the original run).
#   - Set total_steps=400 to finish the original 500-step plan
#     (100 done + 400 new = 500).
# ─────────────────────────────────────────────────────────────────────

SIF=/home/xfengbk/verl_sif/verl_vllm085.sif
ICT_ROOT=/home/xfengbk/LZY/ict_full_package/ICT
CONFIG_NAME=ppo_trainer_js_mask_qwen3_1.7b_math_v100_full
RESUME_CKPT=/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_full/actor/global_step_100

export PATH="/cm/local/apps/apptainer/1.1.9/bin:${PATH}"
export APPTAINER_BINDPATH=/home/xfengbk
unset CUDA_VISIBLE_DEVICES

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR=/home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_full
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/ict_grpo_resume_${TIMESTAMP}.log"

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

export PYTHONPATH="${ICT_ROOT}:${PYTHONPATH:-}"

echo "========================================"
echo "ICT-GRPO RESUME from global_step_100"
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURMD_NODENAME"
echo "GPUs:    $SLURM_JOB_GPUS"
echo "Resume:  ${RESUME_CKPT}"
echo "Steps:   400 (skips js_mask warmup; resumes at step 100 of original 500)"
echo "Log:     ${LOG_FILE}"
echo "Start:   $(date)"
echo "========================================"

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
        actor_rollout_ref.model.path="${RESUME_CKPT}" \
        actor_rollout_ref.actor.js_mask.warmup_steps=0 \
        trainer.total_steps=400 \
        trainer.save_freq=100 \
        trainer.save_at_end=true \
        2>&1 | tee "${LOG_FILE}"

echo "========================================"
echo "End: $(date)"
echo "Resume run complete!"
echo "Log: ${LOG_FILE}"
