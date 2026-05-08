#!/usr/bin/env python3
"""Stage 3: Supervised fine-tuning on data/sft.jsonl.

Usage:
    python 3_sft.py
    python 3_sft.py --device cpu
    python 3_sft.py --resume    # continue from checkpoints/sft.pt

Loads checkpoints/base_best.pt as the starting point and trains the
model on Q&A pairs with masked loss for 3 epochs. Output: sft.pt and
sft_best.pt.
"""
import argparse
import math
import os
import random

import numpy as np
import torch
from tokenizers import Tokenizer

from model import Transformer
from sft_config import SFTConfig
from sft_data import load_sft_records, pad_batch
from sft_utils import (
    do_sft_train_step,
    evaluate_sft,
    load_base_for_sft,
    load_sft_checkpoint,
    sample_qa_completions,
    save_sft_checkpoint,
)
from pretrain_utils import build_optimizer, cosine_lr_with_warmup


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3: SFT fine-tuning")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--resume", action="store_true",
                   help="Resume from checkpoints/sft.pt if it exists.")
    return p.parse_args()


def pick_device(override) -> str:
    if override is not None:
        return override
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    args = parse_args()
    cfg = SFTConfig(seed=args.seed)
    device = pick_device(args.device)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    print("Stage 3: SFT fine-tuning")
    print(f"  device:        {device}")
    print(f"  epochs:        {cfg.epochs}")
    print(f"  effective_bs:  {cfg.batch_size * cfg.grad_accum_steps}")
    print(f"  lr:            {cfg.learning_rate} -> {cfg.min_learning_rate} (cosine)")
    print()

    # Load tokenizer + records
    print("loading sft data...")
    train_records, val_records = load_sft_records(
        sft_path=cfg.sft_data_path,
        tokenizer_path=cfg.tokenizer_path,
        val_fraction=0.1,
        seed=cfg.seed,
        context_length=cfg.context_length,
    )
    print(f"  train records: {len(train_records):,}")
    print(f"  val records:   {len(val_records):,}")

    tokenizer = Tokenizer.from_file(cfg.tokenizer_path)
    pad_id = tokenizer.token_to_id("<pad>")

    # Build model and load base weights
    model = Transformer(cfg).to(device)
    if args.resume and os.path.exists(cfg.checkpoint_path):
        # Resume — model + optimizer
        optimizer = build_optimizer(
            model, cfg.learning_rate, cfg.weight_decay,
            (cfg.beta1, cfg.beta2),
        )
        start_step, start_epoch, best_val_loss = load_sft_checkpoint(
            cfg.checkpoint_path, model, optimizer,
        )
        start_step += 1
        print(f"  resumed from step {start_step - 1}, epoch {start_epoch}, "
              f"best_val_loss {best_val_loss:.4f}")
    else:
        # Fresh start from base_best.pt
        load_base_for_sft(cfg.base_checkpoint_path, model)
        optimizer = build_optimizer(
            model, cfg.learning_rate, cfg.weight_decay,
            (cfg.beta1, cfg.beta2),
        )
        start_step = 0
        start_epoch = 0
        best_val_loss = float("inf")
        print(f"  loaded base from {cfg.base_checkpoint_path}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params:  {n_params:,}")

    # Training loop
    steps_per_epoch = (len(train_records) // cfg.batch_size) // cfg.grad_accum_steps
    max_steps = steps_per_epoch * cfg.epochs
    print(f"  steps/epoch:   {steps_per_epoch}")
    print(f"  max_steps:     {max_steps}")
    print()

    print("training...\n")
    step = start_step
    for epoch in range(start_epoch, cfg.epochs):
        # Shuffle records once per epoch
        rng = random.Random(cfg.seed + epoch)
        epoch_records = list(train_records)
        rng.shuffle(epoch_records)

        for _ in range(steps_per_epoch):
            lr = cosine_lr_with_warmup(
                step, cfg.learning_rate, cfg.min_learning_rate,
                cfg.warmup_steps, max_steps,
            )
            for g in optimizer.param_groups:
                g["lr"] = lr

            loss, grad_norm = do_sft_train_step(
                model, optimizer, cfg, epoch_records, pad_id, device,
            )

            if math.isnan(loss) or math.isinf(loss):
                raise SystemExit(f"NaN loss at step {step}, epoch {epoch}")

            if step % cfg.log_interval == 0:
                print(f"epoch {epoch} step {step:5d} loss {loss:.4f} "
                      f"grad_norm {grad_norm:.4f} lr {lr:.6f}")

            if step % cfg.eval_interval == 0 and step > 0:
                val_loss = evaluate_sft(
                    model, val_records, cfg, pad_id, device,
                )
                print(f"\n--- epoch {epoch} step {step} val_loss {val_loss:.4f} ---")
                samples = sample_qa_completions(
                    model, tokenizer, cfg, device,
                    max_new_tokens=80, temperature=0.8, top_k=40,
                )
                for prompt, completion in samples:
                    print(f"\n{completion}")
                print("---\n")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_sft_checkpoint(
                        model, optimizer, step, epoch, cfg, best_val_loss,
                        cfg.best_checkpoint_path, cfg.tokenizer_path,
                    )
                    print(f"  new best val_loss {best_val_loss:.4f}\n")

            if step % cfg.save_interval == 0 and step > 0:
                save_sft_checkpoint(
                    model, optimizer, step, epoch, cfg, best_val_loss,
                    cfg.checkpoint_path, cfg.tokenizer_path,
                )

            step += 1

    # Final save
    save_sft_checkpoint(
        model, optimizer, step - 1, cfg.epochs - 1, cfg, best_val_loss,
        cfg.checkpoint_path, cfg.tokenizer_path,
    )
    print(f"\ndone. best val_loss {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
