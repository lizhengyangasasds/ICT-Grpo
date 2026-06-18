#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --job-name=inspect
#SBATCH --output=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/inspect_%j.out
#SBATCH --error=/home/xfengbk/LZY/ict_full_package/ICT/eval/logs/inspect_%j.err

set -euo pipefail
SIF=/home/xfengbk/verl_sif/verl_vllm085.sif
ICT_ROOT=/home/xfengbk/LZY/ict_full_package/ICT
export PATH="/cm/local/apps/apptainer/1.1.9/bin:${PATH}"
export APPTAINER_BINDPATH=/home/xfengbk
unset CUDA_VISIBLE_DEVICES
export PYTHONPATH="${ICT_ROOT}:${PYTHONPATH:-}"

apptainer exec --nv \
    --bind "${ICT_ROOT}:${ICT_ROOT}" \
    --bind "/home/xfengbk:/home/xfengbk" \
    --pwd "${ICT_ROOT}/eval" \
    --env PYTHONPATH="${ICT_ROOT}:${PYTHONPATH}" \
    "${SIF}" \
    python3 -c "
import pyarrow.parquet as pq
for path in [
    '/home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data/math500.parquet',
    '/home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data/minerva.parquet',
    '/home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data/olympiad.parquet',
    '/home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data/amc23.parquet',
]:
    print(f'\n=== {path.split(chr(47))[-1]} ===')
    t = pq.read_table(path)
    print('columns:', t.column_names)
    print('rows:', t.num_rows)
    if t.num_rows > 0:
        d = {c: t[c][0].as_py() for c in t.column_names}
        for k, v in d.items():
            print(f'  {k} ({type(v).__name__}): {str(v)[:200]}')
"
