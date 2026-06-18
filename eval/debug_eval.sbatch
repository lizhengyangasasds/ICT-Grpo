#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=eval_debug
#SBATCH --output=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/eval_debug_%j.out
#SBATCH --error=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/eval_debug_%j.err
set -euo pipefail
cd /home/xfengbk/LZY/ict_full_package/ICT/eval
bash debug_eval.sh
