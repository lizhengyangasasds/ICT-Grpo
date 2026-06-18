"""
Base-model sanity check for Qwen3-1.7B using vLLM (GPU).

Goals:
  1. Confirm the model is loadable.
  2. Inspect tokenizer / chat template / special tokens.
  3. Show what the BASE Qwen3-1.7B actually generates for a math prompt
     with and without the chat template.

This is the diagnostic for the "model outputs '!!!!!' " mystery:
  - If RAW prompt also produces '!!!!!...', the weights are bad.
  - If RAW prompt produces sensible text but CHAT-TEMPLATED produces
    '!!!!!', the base model was never SFT'd on <|im_start|>, so the
    chat template is foreign to it.
"""

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "XFORMERS")

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL_PATH = "Qwen/Qwen3-1.7B"

# 1. Tokenizer / chat-template info
print("=" * 70)
print("Tokenizer / chat-template inspection")
print("=" * 70)
tok = AutoTokenizer.from_pretrained(MODEL_PATH)
print(f"eos_token:           {tok.eos_token!r} (id={tok.eos_token_id})")
print(f"pad_token:           {tok.pad_token!r} (id={tok.pad_token_id})")
print(f"bos_token:           {tok.bos_token!r} (id={tok.bos_token_id})")
print(f"has_chat_template:   {tok.chat_template is not None}")
if tok.chat_template:
    snippet = tok.chat_template[:200].replace("\n", "\\n")
    print(f"chat_template[:200]: {snippet!r}")
for label, s in [
    ("<|im_start|>", "<|im_start|>"),
    ("<|im_end|>",   "<|im_end|>"),
    ("<|endoftext|>", "<|endoftext|>"),
]:
    print(f"  {label!r:<16} → {tok.encode(s, add_special_tokens=False)}")

# 2. vLLM load (single GPU, small footprint)
print()
print("=" * 70)
print(f"Loading {MODEL_PATH} into vLLM ...")
print("=" * 70)
llm = LLM(
    model=MODEL_PATH,
    dtype="bfloat16",
    gpu_memory_utilization=0.5,
    max_model_len=4096,
    enforce_eager=True,
)
print("Loaded.")

# 3. Prompts
math_q = ("How many integers between 1000 and 2000 have all three of the numbers "
          "15, 20 and 25 as factors? Let's think step by step and output the final "
          "answer within \\boxed{}.")

raw_prompt = math_q
chat_prompt = tok.apply_chat_template(
    [{"role": "user", "content": math_q}],
    add_generation_prompt=True,
    tokenize=False,
)
trivial_prompt = "Q: What is 2 + 2?\nA:"

# Greedy (no sampling) — easiest to read.
sp_greedy = SamplingParams(
    temperature=0.0, max_tokens=80, stop_token_ids=[tok.eos_token_id],
)
# Light sampling — what training would do.
sp_sample = SamplingParams(
    temperature=0.7, top_p=0.9, top_k=50, max_tokens=80,
    stop_token_ids=[tok.eos_token_id], n=1,
)

# 4. Generate
prompts = [
    ("RAW (math, greedy)",    raw_prompt,    sp_greedy),
    ("RAW (math, sampled)",   raw_prompt,    sp_sample),
    ("CHAT (math, greedy)",   chat_prompt,   sp_greedy),
    ("CHAT (math, sampled)",  chat_prompt,   sp_sample),
    ("RAW (2+2, greedy)",     trivial_prompt, sp_greedy),
]

for name, prompt, sp in prompts:
    print()
    print("=" * 70)
    print(f"[{name}]")
    print("=" * 70)
    if "CHAT" in name:
        print("Prompt (chat-templated, special tokens shown):")
        print(repr(prompt))
    else:
        print("Prompt (raw):")
        print(repr(prompt))
    print()
    out = llm.generate([prompt], sp)
    text = out[0].outputs[0].text
    new_ids = out[0].outputs[0].token_ids
    print(f"Generated {len(new_ids)} tokens:")
    print(f"  ids[:30] = {new_ids[:30]}{'...' if len(new_ids) > 30 else ''}")
    print(f"  finish_reason = {out[0].outputs[0].finish_reason}")
    print()
    print("Generated text:")
    print(text)
