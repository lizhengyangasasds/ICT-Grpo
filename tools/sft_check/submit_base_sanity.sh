#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --job-name=base_sanity
#SBATCH --output=/home/xfengbk/Xuanzhi/logs/base_sanity_%j.out
#SBATCH --error=/home/xfengbk/Xuanzhi/logs/base_sanity_%j.err

mkdir -p /home/xfengbk/Xuanzhi/logs
mkdir -p /home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100

CONDA_ENV=/home/xfengbk/.conda/envs/ict_env
export PATH="${CONDA_ENV}/bin:$PATH"
export LD_LIBRARY_PATH="${CONDA_ENV}/lib:${LD_LIBRARY_PATH:-}"
export CUDA_HOME="${CONDA_ENV}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export NCCL_P2P_DISABLE=1
unset CUDA_VISIBLE_DEVICES

cd /home/xfengbk/LZY/ict_full_package/ICT

echo "==== base-model sanity check on GPU ===="
date
"${CONDA_ENV}"/bin/python tools/sft_check/check_base_model.py
date
echo "==== done ===="
