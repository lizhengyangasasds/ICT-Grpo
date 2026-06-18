#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --job-name=eval_continue
#SBATCH --output=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/eval_cont_%j.out
#SBATCH --error=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/eval_cont_%j.err

set -euo pipefail

SIF=/home/xfengbk/verl_sif/verl_vllm085.sif
ICT_ROOT=/home/xfengbk/LZY/ict_full_package/ICT
export PATH="/cm/local/apps/apptainer/1.1.9/bin:${PATH}"
export APPTAINER_BINDPATH=/home/xfengbk
unset CUDA_VISIBLE_DEVICES
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_NO_FLASH_ATTN=1
export TRANSFORMERS_NO_FLASH_ATTENTION_2=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${ICT_ROOT}:${PYTHONPATH:-}"

# Append to the existing results dir from job 455803
OUT_DIR="/home/xfengbk/LZY/ict_full_package/ICT/eval/results/full_20260618_130717"
mkdir -p "${OUT_DIR}"

echo "=== CONTINUATION EVAL at $(date) ==="
echo "OUT_DIR: ${OUT_DIR}"

# math500 T=0.7, minerva, olympiad (both configs)
apptainer exec --nv \
    --bind "${ICT_ROOT}:${ICT_ROOT}" \
    --bind "/home/xfengbk:/home/xfengbk" \
    --pwd "${ICT_ROOT}/eval" \
    --env PYTHONPATH="${ICT_ROOT}:${PYTHONPATH}" \
    --env HF_HUB_OFFLINE=1 \
    --env TRANSFORMERS_OFFLINE=1 \
    --env TRANSFORMERS_NO_FLASH_ATTN=1 \
    --env TRANSFORMERS_NO_FLASH_ATTENTION_2=1 \
    --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    --env PYTHONFAULTHANDLER=1 \
    --env TOKENIZERS_PARALLELISM=false \
    "${SIF}" \
    python3 -u "${ICT_ROOT}/eval/test_stapo_style.py" \
        --model /home/xfengbk/Xuanzhi/checkpoints/js_mask_qwen3_1.7b_math_v100_full/actor/global_step_200 \
        --data_root /home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data \
        --output_dir "${OUT_DIR}" \
        --benchmarks math500 minerva olympiad \
        --decoding both \
        --n_rollouts_aime 4 \
        --n_rollouts_others 1 \
        --max_new_tokens 1024 \
        --dtype bf16

echo "=== DONE at $(date) ==="
