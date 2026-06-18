#!/bin/bash
#SBATCH --account=peilab
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --job-name=sft_sanity
#SBATCH --output=/home/xfengbk/Xuanzhi/logs/sft_sanity_%j.out
#SBATCH --error=/home/xfengbk/Xuanzhi/logs/sft_sanity_%j.err

CONDA_ENV=/home/xfengbk/.conda/envs/ict_env
export PATH="${CONDA_ENV}/bin:$PATH"
export LD_LIBRARY_PATH="${CONDA_ENV}/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_ATTENTION_BACKEND=XFORMERS
export TRANSFORMERS_ATTN_IMPLEMENTATION=sdpa
unset CUDA_VISIBLE_DEVICES

echo "=== SFT vllm sanity test ==="
echo "Node: $SLURMD_NODENAME"
echo "Start: $(date)"

# patch the safetensors loader before vllm imports it
"${CONDA_ENV}"/bin/python3 -u << 'EOF'
import os, sys
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, '/home/xfengbk/LZY/ict_full_package/ICT')

mp = '/home/xfengbk/.cache/huggingface/hub/models--HuggingFaceTB--qwen3-1.7b-gsm8k-sft/snapshots/b0a537b73930e835e38b349bba1581202022a945'
print('Loading vLLM with model from disk...')
from vllm import LLM, SamplingParams
llm = LLM(model=mp, dtype='float16', gpu_memory_utilization=0.7, max_model_len=2048, enforce_eager=True)
print('LLM built. Sampling...')
sp = SamplingParams(temperature=0.0, max_tokens=300)
prompts = [
    '<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n',
    '<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n',
]
outs = llm.generate(prompts, sp)
for o in outs:
    print('---')
    print('PROMPT TAIL:', repr(o.prompt[-80:]))
    print('COMPLETION:', repr(o.outputs[0].text))
EOF
echo "End: $(date)"
