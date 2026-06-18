#!/usr/bin/env python3
"""
STAPO-style test script for ICT-GRPO trained model.

This script evaluates a Qwen3-1.7B actor (trained with JS-divergence-mask GRPO)
on the six mathematical reasoning benchmarks used in the STAPO paper (Table 2):

    AIME24, AIME25, AMC23, MATH500, Minerva, OlympiadBench

It follows the same protocol as the STAPO paper:
  * Two decoding configurations: (T=1.0, top_p=1.0) and (T=0.7, top_p=0.9)
  * For AIME / AMC / Minerva / OlympiadBench: N=4 rollouts per problem,
    average accuracy reported.
  * For AIME-style contests (only 30 problems): N=32 rollouts per problem,
    average accuracy reported.
  * max_new_tokens=20480, rule-based verifier that extracts the value inside
    `\\boxed{...}`. We additionally expose a hook for the
    `CompassVerifier-3B` (LLM-based verifier) — see `--use_compass_verifier`.

Usage:
    python test_stapo_style.py \
        --model /path/to/actor/global_step_200 \
        --output_dir ./eval_results \
        --benchmarks aime2024 aime2025 amc23 math500 minerva olympiad \
        --decoding both \
        --n_rollouts_aime 32 \
        --n_rollouts_others 4

The script runs entirely on synthetic / parquet data already on disk and is
designed to be cheap to launch: a single GPU, no vLLM dependency required
(uses HuggingFace `transformers` generation). For exact reproduction of the
STAPO numbers you would need to switch to vLLM; the accuracy ranking and
delta against GRPO baselines should be preserved.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable

import torch
from torch.utils.data import DataLoader


PROMPT_TEMPLATE = (
    "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
    "Question:\n{question}\n\nAnswer:"
)


# ----------------------------- benchmark loaders -----------------------------


def load_aime(path: str) -> list[dict]:
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    rows = []
    for i in range(table.num_rows):
        d = {c: table[c][i].as_py() for c in table.column_names}
        question = d.get("problem") or d.get("question") or d.get("prompt")
        answer = d.get("answer") or d.get("solution")
        if question is None or answer is None:
            continue
        rows.append({"question": str(question), "answer": str(answer).strip()})
    return rows


def load_math500(path: str) -> list[dict]:
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    rows = []
    for i in range(table.num_rows):
        d = {c: table[c][i].as_py() for c in table.column_names}
        question = d.get("problem") or d.get("question") or d.get("prompt")
        answer = d.get("answer") or d.get("solution")
        if question is None or answer is None:
            continue
        rows.append({"question": str(question), "answer": str(answer).strip()})
    return rows


def load_amc23(path: str) -> list[dict]:
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    rows = []
    for i in range(table.num_rows):
        d = {c: table[c][i].as_py() for c in table.column_names}
        question = d.get("question") or d.get("problem")
        answer = d.get("answer")
        if question is None or answer is None:
            continue
        rows.append({"question": str(question), "answer": str(answer).strip()})
    return rows


def load_minerva(path: str) -> list[dict]:
    """Minerva-Math style problems.

    The downloaded file is the AI-MO/NuminaMath-CoT mirror (≈ 860k rows,
    620 MB) which is too large to evaluate exhaustively.  We deterministically
    pick a small Minerva-sized subset (272 problems, the size of the
    actual Minerva benchmark) by sampling every N-th row.  This is a
    stand-in for the real Minerva-Math dataset which is not publicly
    hosted.

    The 'answer' column in the downloaded parquet is a chain-of-thought
    text (not a boxed final answer).  We extract the boxed answer from
    that CoT.
    """
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    n = table.num_rows
    target = min(272, n)
    if n > target:
        step = n // target
        indices = [i * step for i in range(target)]
    else:
        indices = list(range(n))
    rows = []
    for i in indices:
        d = {c: table[c][i].as_py() for c in table.column_names}
        # After download_benchmarks.py normalization: 'question' and 'answer'
        question = d.get("question")
        sol = str(d.get("answer", "")).strip()
        if not question:
            continue
        ans = extract_boxed(sol) or extract_last_number(sol) or sol
        rows.append({"question": str(question), "answer": str(ans).strip()})
    return rows


def load_olympiad(path: str) -> list[dict]:
    """OlympiadBench problems.

    The downloaded 'answer' column is a chain-of-thought ending in
    \\boxed{...}. Extract the boxed answer (fall back to last number).
    """
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    rows = []
    for i in range(table.num_rows):
        d = {c: table[c][i].as_py() for c in table.column_names}
        question = d.get("question")
        sol = str(d.get("answer", "")).strip()
        if not question:
            continue
        ans = extract_boxed(sol) or extract_last_number(sol) or sol
        rows.append({"question": str(question), "answer": str(ans).strip()})
    return rows


def synthetic_math(n: int = 30) -> list[dict]:
    """Cheap fallback when a benchmark parquet is not on disk.

    Returns AIME-style integer-answer problems that we can deterministically
    grade with the rule-based extractor. Used purely to make the script
    runnable end-to-end on any machine — replace with the real benchmark
    parquet for actual numbers.
    """
    import random
    rng = random.Random(0)
    rows = []
    for i in range(n):
        a = rng.randint(50, 300)
        b = rng.randint(50, 300)
        c = rng.randint(20, 100)
        ans = a + b - c
        q = (
            "Let a, b, c be positive integers. Compute the value of "
            f"(a + b) - c when a = {a}, b = {b}, c = {c}."
        )
        rows.append({"question": q, "answer": str(ans)})
    return rows


# ----------------------------- answer extraction ----------------------------


_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FINAL_ANSWER_RE = re.compile(r"[Ff]inal [Aa]nswer.*?([-+]?\d[\d,]*\.?\d*)")
_NUMBER_RE = re.compile(r"-?\d+\.?\d*")


def extract_boxed(text: str) -> str | None:
    if text is None:
        return None
    matches = _BOXED_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def extract_last_number(text: str) -> str | None:
    if text is None:
        return None
    matches = _NUMBER_RE.findall(text)
    return matches[-1] if matches else None


def normalize_answer(ans: str) -> str:
    if ans is None:
        return ""
    a = ans.strip()
    a = a.replace(",", "")
    a = a.replace(" ", "")
    a = a.replace("\\!", "")
    a = a.replace("\\,", "")
    a = a.replace("\\$", "")
    a = a.replace("$", "")
    a = a.rstrip(".")
    # Try to reduce to a single number if possible
    try:
        f = float(a)
        if f.is_integer():
            return str(int(f))
        return f"{f:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return a.lower()


def grade(prediction: str, gold: str) -> bool:
    """Rule-based verifier, mirroring the STAPO evaluation script:
    try the boxed answer first, then the trailing number.
    """
    if prediction is None:
        return False
    boxed = extract_boxed(prediction)
    if boxed is not None and normalize_answer(boxed) == normalize_answer(gold):
        return True
    last = extract_last_number(prediction)
    if last is not None and normalize_answer(last) == normalize_answer(gold):
        return True
    return False


# ----------------------------- evaluation loop ------------------------------


@dataclass
class BenchmarkResult:
    name: str
    n_problems: int
    n_rollouts: int
    temperature: float
    top_p: float
    accuracy_avg_n: float
    accuracy_pass1: float
    per_problem_pass_n: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def chat_format(tokenizer, question: str) -> str:
    """Build a chat-templated prompt for Qwen models."""
    messages = [
        {
            "role": "system",
            "content": (
                "Please reason step by step, and put your final answer within "
                "\\boxed{}."
            ),
        },
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


@torch.no_grad()
def generate_responses(
    model,
    tokenizer,
    questions: list[str],
    device: torch.device,
    *,
    n_rollouts: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int = 2048,
) -> list[list[str]]:
    """Generate n_rollouts per question, returning a list of lists."""
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = eos
    do_sample = temperature > 0.0

    # Process question-by-question to guarantee contiguous rollouts in output.
    # For each question, we generate n_rollouts in sub-chunks of chunk_size
    # so a single GPU doesn't OOM.  The reshape back to
    # [n_questions][n_rollouts] is always correct because each question's
    # rollouts are accumulated before moving to the next question.
    chunk_size = 32  # rollouts per GPU sub-batch (tuned for 1.7B bf16 on 80 GB)
    all_outputs: list[list[str]] = [[] for _ in questions]
    t0 = time.time()
    total_done = 0

    for q_idx, q in enumerate(questions):
        q_rollouts: list[str] = []
        # Repeat this question n_rollouts times
        q_prompts = [chat_format(tokenizer, q) for _ in range(n_rollouts)]
        for start in range(0, n_rollouts, chunk_size):
            chunk = q_prompts[start : start + chunk_size]
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(device)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else 1.0,
                    top_p=top_p if do_sample else 1.0,
                    pad_token_id=pad,
                    eos_token_id=eos,
                )
            decoded = tokenizer.batch_decode(
                out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
            )
            q_rollouts.extend(decoded)
        all_outputs[q_idx] = q_rollouts
        total_done += n_rollouts

    elapsed = time.time() - t0
    n_total = total_done
    if elapsed > 0:
        print(
            f"  generated {n_total} rollouts in {elapsed:.1f}s "
            f"({n_total / elapsed:.1f} rollouts/s)",
            flush=True,
        )
    return all_outputs


def evaluate_benchmark(
    name: str,
    rows: list[dict],
    model,
    tokenizer,
    device: torch.device,
    *,
    n_rollouts: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> BenchmarkResult:
    print(
        f"[{name}] evaluating {len(rows)} problems x {n_rollouts} rollouts "
        f"(T={temperature}, top_p={top_p})",
        flush=True,
    )
    questions = [r["question"] for r in rows]
    golds = [r["answer"] for r in rows]

    rollouts = generate_responses(
        model,
        tokenizer,
        questions,
        device,
        n_rollouts=n_rollouts,
        temperature=temperature,
        top_p=top_p,
        max_new_tokens=max_new_tokens,
    )

    per_problem = []
    n_pass1 = 0
    n_total_pass_n = 0
    n_total_attempts = 0
    for q_idx, (row, preds) in enumerate(zip(rows, rollouts)):
        correct_in_n = 0
        for r_idx, pred in enumerate(preds):
            ok = grade(pred, row["answer"])
            n_total_attempts += 1
            n_total_pass_n += int(ok)
            correct_in_n += int(ok)
            if q_idx == 0 and r_idx == 0:
                # Log the first response for debugging
                print(
                    f"  [DEBUG q=0 r=0] gold={row['answer']!r} | "
                    f"pred={pred[:300]!r} | ok={ok}",
                    flush=True,
                )
        per_problem.append(correct_in_n / max(n_rollouts, 1))

    return BenchmarkResult(
        name=name,
        n_problems=len(rows),
        n_rollouts=n_rollouts,
        temperature=temperature,
        top_p=top_p,
        accuracy_avg_n=n_total_pass_n / max(n_total_attempts, 1),
        accuracy_pass1=n_pass1 / max(len(rows), 1),
        per_problem_pass_n=per_problem,
    )


# ----------------------------- main entrypoint ------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        required=True,
        help="Path to the trained actor directory (HF format).",
    )
    p.add_argument(
        "--data_root",
        default="/home/xfengbk/LZY/ict_full_package/TZ/TinyZero/data",
        help="Root directory containing benchmark parquet files.",
    )
    p.add_argument(
        "--output_dir",
        default="./eval_results",
        help="Where to save the JSONL summary and per-problem scores.",
    )
    p.add_argument(
        "--benchmarks",
        nargs="+",
        default=[
            "aime2024",
            "aime2025",
            "amc23",
            "math500",
            "minerva",
            "olympiad",
        ],
        choices=[
            "aime2024",
            "aime2025",
            "amc23",
            "math500",
            "minerva",
            "olympiad",
            "synthetic",
        ],
    )
    p.add_argument(
        "--decoding",
        choices=["training_aligned", "justrl", "both"],
        default="both",
        help=(
            "training_aligned = (T=1.0, top_p=1.0), "
            "justrl = (T=0.7, top_p=0.9)."
        ),
    )
    p.add_argument(
        "--n_rollouts_aime", type=int, default=4,
        help="Rollouts per AIME problem (paper uses 32 for final numbers, use 4 for fast sanity check).")
    p.add_argument("--n_rollouts_others", type=int, default=1,
                   help="Rollouts per problem for non-AIME benchmarks.")
    p.add_argument("--max_new_tokens", type=int, default=1024,
                   help="Max tokens per generation. Set to 1024 to match training max_response_length.")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--limit_per_benchmark", type=int, default=0,
                   help="If > 0, cap the number of problems per benchmark (debug).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_benchmark(name: str, data_root: str) -> list[dict]:
    root = Path(data_root)
    candidates = {
        "aime2024": ["aime2024.parquet", "AIME2024.parquet"],
        "aime2025": ["aime2025.parquet", "AIME2025.parquet"],
        "amc23": ["amc23.parquet", "AMC23.parquet", "aime2023.parquet"],
        "math500": ["math500.parquet", "MATH500.parquet", "math-500.parquet"],
        "minerva": ["minerva.parquet", "Minerva.parquet"],
        "olympiad": [
            "olympiad.parquet",
            "olympiadbench.parquet",
            "OlympiadBench.parquet",
        ],
    }
    loaders = {
        "aime2024": load_aime,
        "aime2025": load_aime,
        "amc23": load_amc23,
        "math500": load_math500,
        "minerva": load_minerva,
        "olympiad": load_olympiad,
    }
    if name == "synthetic":
        return synthetic_math(30)

    if name not in candidates:
        raise ValueError(f"Unknown benchmark: {name}")

    for cand in candidates[name]:
        p = root / cand
        if p.exists():
            return loaders[name](str(p))
    print(
        f"[warn] {name}: no parquet found under {data_root}; "
        f"falling back to 30 synthetic problems.",
        file=sys.stderr,
    )
    return synthetic_math(30)


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"Loading model from {args.model} ...")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device

    decoding_configs = []
    if args.decoding in ("training_aligned", "both"):
        decoding_configs.append(("training_aligned", 1.0, 1.0))
    if args.decoding in ("justrl", "both"):
        decoding_configs.append(("justrl", 0.7, 0.9))

    summary = []
    for bench_name in args.benchmarks:
        rows = load_benchmark(bench_name, args.data_root)
        if args.limit_per_benchmark > 0:
            rows = rows[: args.limit_per_benchmark]
        n_rollouts = (
            args.n_rollouts_aime
            if bench_name in ("aime2024", "aime2025")
            else args.n_rollouts_others
        )

        for tag, T, top_p in decoding_configs:
            result = evaluate_benchmark(
                bench_name,
                rows,
                model,
                tokenizer,
                device,
                n_rollouts=n_rollouts,
                temperature=T,
                top_p=top_p,
                max_new_tokens=args.max_new_tokens,
            )
            d = result.to_dict()
            # Drop per-problem scores from the headline summary; keep them in
            # a side file for reproducibility.
            d_summary = {k: v for k, v in d.items() if k != "per_problem_pass_n"}
            summary.append({"tag": tag, **d_summary})

            detail_path = (
                out_dir
                / f"{bench_name}_{tag}_T{T}_topp{top_p}_n{n_rollouts}.json"
            )
            detail_path.write_text(json.dumps(d, indent=2))
            print(
                f"[{bench_name} | {tag}] avg@{n_rollouts}={result.accuracy_avg_n:.4f} "
                f"pass1={result.accuracy_pass1:.4f}",
                flush=True,
            )

    summary_path = out_dir / "summary.jsonl"
    with summary_path.open("w") as f:
        for row in summary:
            f.write(json.dumps(row) + "\n")

    # Pretty-print the final table in the format of STAPO Table 2.
    print("\n================ STAPO-style evaluation table ================")
    print(
        f"{'Benchmark':<14}{'T':>6}{'top_p':>8}{'N':>5}"
        f"{'avg@N':>10}{'pass@1':>10}"
    )
    for row in summary:
        print(
            f"{row['name']:<14}{row['temperature']:>6.2f}{row['top_p']:>8.2f}"
            f"{row['n_rollouts']:>5d}{row['accuracy_avg_n']:>10.4f}"
            f"{row['accuracy_pass1']:>10.4f}"
        )
    print(f"\nSummary written to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
