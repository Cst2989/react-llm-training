#!/usr/bin/env python3
"""Stage 2: Pretrain the base transformer on data/prose.jsonl.

Usage:
    python 2_pretrain.py
    python 2_pretrain.py --device cpu
    python 2_pretrain.py --resume   # continue from checkpoints/base.pt

Long-running (~18-30 hours on M-series Mac). Resumable: rerun with
--resume to continue from the last checkpoint (saved every 2000 steps).
"""
import argparse
import math
import os
import random

import numpy as np
import torch
from tokenizers import Tokenizer

from data_utils import split_train_val
from model import Transformer
from pretrain_config import PretrainConfig
from pretrain_utils import (
    build_optimizer,
    cosine_lr_with_warmup,
    do_train_step,
    evaluate,
    generate,
    load_checkpoint,
    save_checkpoint,
)


SAMPLE_PROMPT = "useEffect is a React hook that"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: pretrain base transformer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (mps/cpu/cuda); auto-detected if omitted.",
    )
    p.add_argument("--resume", action="store_true",
                   help="Resume from checkpoints/base.pt if it exists.")
    return p.parse_args()


def pick_device(override: str | None) -> str:
    if override is not None:
        return override
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    args = parse_args()
    cfg = PretrainConfig(seed=args.seed)
    device = pick_device(args.device)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    print(f"Stage 2: pretrain base transformer")
    print(f"  device:       {device}")
    print(f"  vocab_size:   {cfg.vocab_size}")
    print(f"  context_len:  {cfg.context_length}")
    print(f"  layers:       {cfg.n_layers} x ({cfg.embed_dim} embed, {cfg.n_heads} heads, {cfg.ffn_dim} ffn)")
    print(f"  effective_bs: {cfg.batch_size * cfg.grad_accum_steps}")
    print(f"  max_steps:    {cfg.max_steps}")
    print(f"  lr:           {cfg.learning_rate} -> {cfg.min_learning_rate} (cosine, warmup {cfg.warmup_steps})")
    print()

    # Encode (or load cached) train + val tokens
    print("loading tokens...")
    train_tokens, val_tokens = split_train_val(
        prose_path=cfg.prose_path,
        tokenizer_path=cfg.tokenizer_path,
        train_path=cfg.train_tokens_path,
        val_path=cfg.val_tokens_path,
        val_fraction=0.05,
    )
    print(f"  train tokens: {len(train_tokens):,}")
    print(f"  val tokens:   {len(val_tokens):,}")

    # Model + optimizer
    model = Transformer(cfg).to(device)
    model.apply(model._init_weights)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params:,}")

    optimizer = build_optimizer(
        model,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
    )

    # Resume if requested
    start_step = 0
    best_val_loss = float("inf")
    if args.resume and os.path.exists(cfg.checkpoint_path):
        start_step, best_val_loss = load_checkpoint(
            cfg.checkpoint_path, model, optimizer,
        )
        start_step += 1
        print(f"  resumed from step {start_step - 1}, best_val_loss {best_val_loss:.4f}")

    # Tokenizer for in-training sampling
    tokenizer = Tokenizer.from_file(cfg.tokenizer_path)

    print("\ntraining...\n")
    nan_recovery_used = False

    for step in range(start_step, cfg.max_steps):
        # Update learning rate
        lr = cosine_lr_with_warmup(
            step, cfg.learning_rate, cfg.min_learning_rate,
            cfg.warmup_steps, cfg.max_steps,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr

        # One training step
        loss, grad_norm = do_train_step(
            model, optimizer, cfg, train_tokens, device,
        )

        # NaN watchdog
        if math.isnan(loss) or math.isinf(loss):
            if nan_recovery_used:
                raise SystemExit(
                    f"NaN loss twice in a row at step {step}. "
                    f"Recommend --device cpu and rerun."
                )
            print(f"\n!! NaN/Inf loss at step {step}, attempting recovery !!")
            start_step_recovered, best_val_loss = load_checkpoint(
                cfg.checkpoint_path, model, optimizer,
            )
            for g in optimizer.param_groups:
                g["lr"] = g["lr"] * 0.5
            nan_recovery_used = True
            print(f"   rolled back to step {start_step_recovered}, lr halved\n")
            continue
        else:
            nan_recovery_used = False  # reset on a healthy step

        # Periodic logging
        if step % cfg.log_interval == 0:
            print(f"step {step:6d} loss {loss:.4f} grad_norm {grad_norm:.4f} lr {lr:.6f}")

        # Periodic evaluation + sample
        if step % cfg.eval_interval == 0 and step > 0:
            val_loss = evaluate(model, val_tokens, cfg, device)
            prompt_ids = tokenizer.encode(SAMPLE_PROMPT).ids
            prompt = torch.tensor(
                [tokenizer.token_to_id("<bos>")] + prompt_ids,
                dtype=torch.int64,
            ).unsqueeze(0).to(device)
            sample_ids = generate(
                model, prompt, max_new_tokens=100, temperature=0.8, top_k=40,
            )
            sample_text = tokenizer.decode(sample_ids[0].tolist())
            print(f"\n--- step {step} val_loss {val_loss:.4f} ---")
            print(f"sample: {sample_text}")
            print("---\n")

            # Save best
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model, optimizer, step, cfg, best_val_loss,
                    cfg.best_checkpoint_path, cfg.tokenizer_path,
                )
                print(f"  new best val_loss {best_val_loss:.4f}, saved to {cfg.best_checkpoint_path}\n")

        # Periodic checkpointing
        if step % cfg.save_interval == 0 and step > 0:
            save_checkpoint(
                model, optimizer, step, cfg, best_val_loss,
                cfg.checkpoint_path, cfg.tokenizer_path,
            )

    # Final save
    save_checkpoint(
        model, optimizer, cfg.max_steps - 1, cfg, best_val_loss,
        cfg.checkpoint_path, cfg.tokenizer_path,
    )
    print(f"\ndone. best val_loss {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
