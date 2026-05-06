#!/usr/bin/env python3
"""Stage 0: Synthetic data generation entrypoint.

Generates three datasets via the Anthropic API:
- data/prose.jsonl  ~100K paragraphs (~40MB) for pretraining
- data/sft.jsonl    ~8K Q&A pairs (~5MB) for supervised fine-tuning
- data/dpo.jsonl    ~2.5K preference triples (~2MB) for DPO

Resumable: rerun after a crash and it will count existing records and continue.

Cost: roughly $10-30 with Sonnet 4.6 + prompt caching. Verify cache hits in
the first batch's printed usage to confirm caching is working.

Usage:
    export ANTHROPIC_API_KEY=...
    python 0_generate_data.py
    python 0_generate_data.py --prose-target 100 --sft-target 20 --dpo-target 10  # smoke run
    python 0_generate_data.py --skip-prose --skip-sft   # resume only DPO
"""
import argparse
import asyncio
import os
import random

import anthropic
import numpy as np

from gen_config import Config
from gen_io import shuffle_file
from gen_pipeline import generate_dpo, generate_prose, generate_sft


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 0: synthetic data generation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default=None, help="Override model ID")
    p.add_argument("--prose-target", type=int, default=None)
    p.add_argument("--sft-target", type=int, default=None)
    p.add_argument("--dpo-target", type=int, default=None)
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--skip-prose", action="store_true")
    p.add_argument("--skip-sft", action="store_true")
    p.add_argument("--skip-dpo", action="store_true")
    p.add_argument("--no-shuffle", action="store_true")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config(seed=args.seed)
    if args.model is not None:
        cfg.model = args.model
    if args.prose_target is not None:
        cfg.prose_target = args.prose_target
    if args.sft_target is not None:
        cfg.sft_target = args.sft_target
    if args.dpo_target is not None:
        cfg.dpo_target = args.dpo_target
    if args.max_concurrency is not None:
        cfg.max_concurrency = args.max_concurrency
    return cfg


async def main_async(args: argparse.Namespace) -> None:
    cfg = build_config(args)

    # Seed Python's random and numpy per shared conventions in the README.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    print(f"Stage 0: data generation")
    print(f"  model:           {cfg.model}")
    print(f"  prose target:    {cfg.prose_target} -> {cfg.prose_path}")
    print(f"  sft target:      {cfg.sft_target} -> {cfg.sft_path}")
    print(f"  dpo target:      {cfg.dpo_target} -> {cfg.dpo_path}")
    print(f"  max_concurrency: {cfg.max_concurrency}")
    print(f"  batch_size:      {cfg.batch_size} (dpo: {cfg.dpo_batch_size})")
    print(f"  seed:            {cfg.seed}")
    print()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY not set")

    client = anthropic.AsyncAnthropic(max_retries=5)

    if not args.skip_prose:
        await generate_prose(cfg, client=client)
    if not args.skip_sft:
        await generate_sft(cfg, client=client)
    if not args.skip_dpo:
        await generate_dpo(cfg, client=client)

    if not args.no_shuffle:
        print("\nfinal shuffle (seeded for reproducibility)")
        shuffle_file(cfg.prose_path, seed=cfg.seed)
        shuffle_file(cfg.sft_path, seed=cfg.seed + 1)
        shuffle_file(cfg.dpo_path, seed=cfg.seed + 2)
        print("done.")


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
