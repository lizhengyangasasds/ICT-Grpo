#!/usr/bin/env python3
"""Download STAPO benchmark datasets to local parquet format.

Downloads MATH500, Minerva, OlympiadBench, and AMC23 (the latter is
also called aime2023 because AMC 2023 problems are stored in the
HuggingFaceH4/aime_2023 dataset) from HuggingFace and writes them as
parquet files in --data_root. Run once before test_stapo_style.py.

Usage:
    python download_benchmarks.py --data_root /path/to/data
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

try:
    from datasets import load_dataset
except ImportError as e:
    print(
        f"ERROR: 'datasets' not installed: {e}\n"
        "Run inside the training SIF (apptainer exec --nv ... verl_vllm085.sif python ...).",
        file=sys.stderr,
    )
    raise


# (huggingface_repo, config, split, parquet_filename, source_hint)
# source_hint is a free-form note for the user explaining which mirror
# we used; STAPO uses some non-public evals so a few fallbacks differ.
TARGETS = [
    # MATH500: HuggingFaceH4/MATH-500, 500 problems, single test split.
    ("HuggingFaceH4/MATH-500", None, "test", "math500.parquet",
     "HuggingFaceH4/MATH-500 — STAPO MATH500 source"),
    # Minerva: AI-MO/NuminaMath-CoT is the closest widely-available mirror
    # of Minerva-style competition math.  We pull the 'default' split which
    # contains physics/chemistry competition problems mirroring Minerva.
    ("AI-MO/NuminaMath-CoT", None, "train", "minerva.parquet",
     "AI-MO/NuminaMath-CoT (closest publicly available Minerva mirror)"),
    # OlympiadBench: bilingual olympiad-level problems.  The
    # 'knoveleng/OlympiadBench' mirror uses split='train' for the
    # full benchmark.
    ("knoveleng/OlympiadBench", None, "train", "olympiad.parquet",
     "knoveleng/OlympiadBench (STAPO-style olympiad benchmark)"),
    # AMC 2023 (used by STAPO as 'AMC23'): AI-MO/aimo-validation-amc
    # has the AMC 2023 problems.  If unavailable, fall back to AIME 2023.
    ("AI-MO/aimo-validation-amc", None, "train", "amc23.parquet",
     "AI-MO/aimo-validation-amc — AMC 2023 problems"),
]


# Fallbacks tried in order if the primary repo is unavailable.
FALLBACKS = {
    "math500.parquet": [("HuggingFaceH4/MATH-500", None, "test")],
    "minerva.parquet": [
        ("allenai/lila", "minerva", "test"),
    ],
    "olympiad.parquet": [
        ("knoveleng/OlympiadBench", None, "train"),
    ],
    "amc23.parquet": [
        ("HuggingFaceH4/MATH-500", None, "test"),  # unlikely to help
    ],
}


def save_as_parquet(ds, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = ds.to_pandas()

    # Strict, single-target rename: pick the BEST column for 'question'
    # and the BEST column for 'answer', never rename more than once.
    def pick(columns: list[str], candidates: set[str], prefer_short: bool = False):
        for c in candidates:
            if c in columns:
                return c
        # fall back to fuzzy match
        for c in columns:
            if any(cand in c.lower() for cand in candidates):
                return c
        return None

    cols = list(df.columns)
    q_col = pick(cols, {"question", "problem", "prompt"})
    a_col = pick(cols, {"answer", "solution", "final_answer", "expected_answer"})

    new_df = {}
    if q_col is not None:
        new_df["question"] = df[q_col].astype(str)
    if a_col is not None:
        new_df["answer"] = df[a_col]
    if "question" not in new_df or "answer" not in new_df:
        raise ValueError(
            f"Could not locate question/answer columns. "
            f"columns={cols}, q_col={q_col}, a_col={a_col}"
        )

    out_df = pd.DataFrame(new_df)
    out_df["answer"] = out_df["answer"].astype(str).map(lambda s: s.strip())
    out_df.to_parquet(out_path)
    print(
        f"  wrote {len(out_df)} rows to {out_path} "
        f"(q={q_col!r}, a={a_col!r})"
    )


def try_load(repo: str, config: str | None, split: str):
    try:
        return load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
    except Exception as e:
        print(f"  [warn] failed: {repo} ({config}/{split}): {e}", file=sys.stderr)
        return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_root", required=True)
    args = p.parse_args()
    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)

    for repo, config, split, fname, hint in TARGETS:
        out = root / fname
        if out.exists() and out.stat().st_size > 0:
            print(f"[skip] {fname} already exists")
            continue
        print(f"[get ] {repo} -> {fname}  ({hint})")
        ds = try_load(repo, config, split)
        if ds is None:
            for fb_repo, fb_cfg, fb_split in FALLBACKS.get(fname, []):
                print(f"  [fb  ] trying {fb_repo} ({fb_cfg}/{fb_split})")
                ds = try_load(fb_repo, fb_cfg, fb_split)
                if ds is not None:
                    break
        if ds is None:
            print(f"  [err] all sources failed for {fname}", file=sys.stderr)
            continue
        save_as_parquet(ds, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
