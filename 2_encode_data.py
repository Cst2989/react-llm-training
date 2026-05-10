#!/usr/bin/env python3
"""Stage 2 setup: encode prose.jsonl into the train/val tensors that
2_pretrain.py loads on startup.

Run this once before kicking off the long pretraining run so the ~30
seconds of encoding work happens up front instead of inside the training
script's first action.

Outputs:
    data/prose_tokens.pt  — ~37 MB, ~5.5M int64 tokens (training set)
    data/val_tokens.pt    — ~1.9 MB, ~280K int64 tokens (validation set)

The split is 95/5 by paragraph index, deterministic across runs. On
subsequent invocations the function short-circuits if both output files
already exist on disk.
"""
from pretrain_config import PretrainConfig
from data_utils import split_train_val


def main() -> None:
    cfg = PretrainConfig()
    train, val = split_train_val(
        prose_path=cfg.prose_path,
        tokenizer_path=cfg.tokenizer_path,
        train_path=cfg.train_tokens_path,
        val_path=cfg.val_tokens_path,
        val_fraction=0.05,
    )
    print(f"train tokens: {len(train):,}")
    print(f"val tokens:   {len(val):,}")


if __name__ == "__main__":
    main()
