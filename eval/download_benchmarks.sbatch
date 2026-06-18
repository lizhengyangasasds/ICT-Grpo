#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --job-name=dl_benchmarks
#SBATCH --output=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/dl_%j.out
#SBATCH --error=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/dl_%j.err

set -euo pipefail
unset CUDA_VISIBLE_DEVICES
# /home is full (200/200 GB); put the HF cache on the local root fs.
export HF_HOME=/tmp/hf_cache
mkdir -p "${HF_HOME}"

SIF=/home/xfengbk/verl_sif/verl_vllm085.sif
ICT_ROOT=/home/xfengbk/LZY/ict_full_package/ICT
export PATH="/cm/local/apps/apptainer/1.1.9/bin:${PATH}"
export APPTAINER_BINDPATH=/home/xfengbk
export PYTHONPATH="${ICT_ROOT}:${PYTHONPATH:-}"

apptainer exec --nv \
    --bind "${ICT_ROOT}:${ICT_ROOT}" \
    --bind "/home/xfengbk:/home/xfengbk" \
    --bind "/tmp:/tmp" \
    --pwd "${ICT_ROOT}/eval" \
    --env PYTHONPATH="${PYTHONPATH}" \
    --env HF_HOME="${HF_HOME}" \
    "${SIF}" \
    python3 -u "${ICT_ROOT}/eval/download_benchmarks.py" \
        --data_root /home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data
