#!/usr/bin/env python3
"""Stage 1: Train a BPE tokenizer on data/prose.jsonl.

Usage:
    python 1_train_tokenizer.py
    python 1_train_tokenizer.py --vocab-size 4096 --output-path ./scratch.json
"""
import argparse
import os
import random

import numpy as np

from tok_utils import (
    SPECIAL_TOKENS,
    assert_special_token_ids,
    first_merged_tokens,
    round_trip_check,
    token_stats_for_sft,
    train_tokenizer,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: train BPE tokenizer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prose-path", type=str, default="data/prose.jsonl")
    p.add_argument("--sft-path", type=str, default="data/sft.jsonl")
    p.add_argument("--output-path", type=str, default="checkpoints/tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--skip-sanity-checks", action="store_true",
                   help="Skip post-training sanity checks (used by tests).")
    return p.parse_args()


def run_sanity_checks(tokenizer, sft_path: str, seed: int, expected_vocab_size: int) -> None:
    print("\n=== sanity checks ===\n")

    # 1. Vocabulary size
    actual_vocab = tokenizer.get_vocab_size()
    print(f"vocab_size: {actual_vocab}")
    assert actual_vocab == expected_vocab_size, (
        f"expected {expected_vocab_size}, got {actual_vocab}"
    )

    # 2. Special token IDs locked
    assert_special_token_ids(tokenizer)
    print("special token IDs: pad=0 bos=1 eos=2 unk=3 OK")

    # 3. Top 20 merge tokens
    print("\ntop 20 merge tokens (by ID, after specials + bytes):")
    for token, tid in first_merged_tokens(tokenizer, n=20):
        print(f"  id={tid:5d}  {token!r}")

    # 4. Round-trip on 5 React-prose samples
    samples = [
        "useState is a React hook.",
        "useEffect runs after a render.",
        "Props flow from parent to child.",
        "React.memo skips re-renders when props are unchanged.",
        "Lifting state up means moving state to a common parent.",
    ]
    print("\nround-trip check (5 samples):")
    rt = round_trip_check(tokenizer, samples)
    for text, passed, decoded in rt:
        marker = "OK " if passed else "FAIL"
        print(f"  {marker} {text!r}")
        if not passed:
            print(f"     decoded: {decoded!r}")
    assert all(passed for _, passed, _ in rt), "round-trip failures"

    # 5. SFT token-length stats
    if os.path.exists(sft_path):
        print("\nSFT token-length stats (100 samples):")
        stats = token_stats_for_sft(tokenizer, sft_path, sample_size=100, seed=seed)
        print(f"  sample_size: {stats['sample_size']}")
        print(f"  mean:        {stats['mean']:.1f}")
        print(f"  min:         {stats['min']}")
        print(f"  p95:         {stats['p95']}")
        print(f"  max:         {stats['max']}")
        if stats["max"] > 256:
            print(f"  WARNING: max ({stats['max']}) exceeds context length 256.")
            print(f"  Stage 3 will need to truncate or skip these records.")
    else:
        print(f"\nSFT file not found at {sft_path}; skipping token-length stats.")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    print(f"Stage 1: train BPE tokenizer")
    print(f"  prose_path:  {args.prose_path}")
    print(f"  sft_path:    {args.sft_path}")
    print(f"  output_path: {args.output_path}")
    print(f"  vocab_size:  {args.vocab_size}")
    print(f"  seed:        {args.seed}")
    print()

    if not os.path.exists(args.prose_path):
        raise SystemExit(f"prose file not found: {args.prose_path}")

    print("training...")
    tokenizer = train_tokenizer(
        prose_path=args.prose_path,
        output_path=args.output_path,
        vocab_size=args.vocab_size,
    )
    size_kb = os.path.getsize(args.output_path) / 1024
    print(f"saved tokenizer to {args.output_path} ({size_kb:.1f} KB)")

    if not args.skip_sanity_checks:
        run_sanity_checks(tokenizer, args.sft_path, args.seed, args.vocab_size)

    print("\ndone.")


if __name__ == "__main__":
    main()
