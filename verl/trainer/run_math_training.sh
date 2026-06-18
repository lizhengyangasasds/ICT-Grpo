#!/bin/bash
set -e
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=lo,eth0
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=0
export NCCL_BLOCKING_WAIT=0
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=3600
export CUDA_LAUNCH_BLOCKING=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAY_DEDUP_LOGS=0
export PYTHONUNBUFFERED=1

LOG_FILE="/tmp/training_math_entropy_$(date +%Y%m%d_%H%M%S).log"
echo "Starting training... Log: $LOG_FILE"

cd /home/user/Xuanzhi/TinyZero/verl/trainer
python main_ppo.py --config-path config --config-name ppo_trainer_entropy_mask_1.5b_math > "$LOG_FILE" 2>&1
