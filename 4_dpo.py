#!/usr/bin/env python3
"""Stage 4: DPO fine-tuning on data/dpo.jsonl.

Usage:
    python 4_dpo.py
    python 4_dpo.py --device cpu
    python 4_dpo.py --resume

Loads checkpoints/sft_best.pt as the starting weights for both the
policy and a frozen reference, then trains the policy on preference
pairs for one epoch. Output: dpo.pt and dpo_best.pt.
"""
import argparse
import math
import os
import random

import numpy as np
import torch
from tokenizers import Tokenizer

from model import Transformer
from dpo_config import DPOConfig
from dpo_data import load_dpo_records
from dpo_utils import (
    do_dpo_train_step,
    evaluate_dpo,
    load_dpo_checkpoint,
    load_sft_for_dpo,
    save_dpo_checkpoint,
)
from pretrain_utils import build_optimizer, cosine_lr_with_warmup
from sft_utils import sample_qa_completions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4: DPO fine-tuning")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--resume", action="store_true")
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
    cfg = DPOConfig(seed=args.seed)
    device = pick_device(args.device)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    print("Stage 4: DPO fine-tuning")
    print(f"  device:        {device}")
    print(f"  beta:          {cfg.dpo_beta}")
    print(f"  effective_bs:  {cfg.batch_size * cfg.grad_accum_steps}")
    print(f"  lr:            {cfg.learning_rate} -> {cfg.min_learning_rate} (cosine)")
    print()

    # Data
    print("loading dpo data...")
    train_records, val_records = load_dpo_records(
        dpo_path=cfg.dpo_data_path,
        tokenizer_path=cfg.tokenizer_path,
        val_fraction=0.1,
        seed=cfg.seed,
        context_length=cfg.context_length,
    )
    print(f"  train records: {len(train_records):,}")
    print(f"  val records:   {len(val_records):,}")

    tokenizer = Tokenizer.from_file(cfg.tokenizer_path)
    pad_id = tokenizer.token_to_id("<pad>")

    # Models: policy + frozen reference, both starting from sft_best.pt
    policy = Transformer(cfg).to(device)
    reference = Transformer(cfg).to(device)
    if args.resume and os.path.exists(cfg.checkpoint_path):
        # Resume policy from dpo.pt; reference still starts from sft_best.pt
        load_sft_for_dpo(cfg.sft_checkpoint_path, policy, reference)  # initialize reference
        optimizer = build_optimizer(
            policy, cfg.learning_rate, cfg.weight_decay,
            (cfg.beta1, cfg.beta2),
        )
        # Now overwrite policy with the more-recent dpo.pt
        start_step, best_val_loss = load_dpo_checkpoint(
            cfg.checkpoint_path, policy, optimizer,
        )
        start_step += 1
        print(f"  resumed from step {start_step - 1}, best_val_loss {best_val_loss:.4f}")
    else:
        load_sft_for_dpo(cfg.sft_checkpoint_path, policy, reference)
        optimizer = build_optimizer(
            policy, cfg.learning_rate, cfg.weight_decay,
            (cfg.beta1, cfg.beta2),
        )
        start_step = 0
        best_val_loss = float("inf")
        print(f"  loaded sft from {cfg.sft_checkpoint_path}")

    n_params = sum(p.numel() for p in policy.parameters())
    print(f"  model params:  {n_params:,}")

    # Steps
    steps_per_epoch = (len(train_records) // cfg.batch_size) // cfg.grad_accum_steps
    max_steps = max(1, steps_per_epoch * cfg.epochs)
    print(f"  steps/epoch:   {steps_per_epoch}")
    print(f"  max_steps:     {max_steps}")
    print()

    print("training...\n")
    step = start_step
    for epoch in range(cfg.epochs):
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

            loss, diag = do_dpo_train_step(
                policy, reference, optimizer, cfg,
                epoch_records, pad_id, device,
            )
            if math.isnan(loss) or math.isinf(loss):
                raise SystemExit(f"NaN loss at step {step}")

            if step % cfg.log_interval == 0:
                margin_avg = diag["margin"].mean().item()
                acc = diag["reward_accuracy"].item()
                print(f"step {step:4d} loss {loss:.4f} "
                      f"margin {margin_avg:+.4f} "
                      f"reward_acc {acc:.2f} "
                      f"grad_norm {diag['grad_norm'].item():.4f} "
                      f"lr {lr:.6f}")

            if step % cfg.eval_interval == 0 and step > 0:
                val_loss, val_margin, val_acc = evaluate_dpo(
                    policy, reference, val_records, cfg, pad_id, device,
                )
                print(f"\n--- step {step} val_loss {val_loss:.4f} "
                      f"margin {val_margin:+.4f} reward_acc {val_acc:.2f} ---")
                samples = sample_qa_completions(
                    policy, tokenizer, cfg, device,
                    max_new_tokens=80, temperature=0.8, top_k=40,
                )
                for _, completion in samples:
                    print(f"\n{completion}")
                print("---\n")

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_dpo_checkpoint(
                        policy, optimizer, step, cfg, best_val_loss,
                        cfg.best_checkpoint_path, cfg.tokenizer_path,
                        reference_checkpoint=cfg.sft_checkpoint_path,
                    )
                    print(f"  new best val_loss {best_val_loss:.4f}\n")

            if step % cfg.save_interval == 0 and step > 0:
                save_dpo_checkpoint(
                    policy, optimizer, step, cfg, best_val_loss,
                    cfg.checkpoint_path, cfg.tokenizer_path,
                    reference_checkpoint=cfg.sft_checkpoint_path,
                )

            step += 1

    # Force a final eval + save so the artifact exists regardless of where
    # the step counter happened to land.
    final_step = max(step - 1, 0)
    val_loss, val_margin, val_acc = evaluate_dpo(
        policy, reference, val_records, cfg, pad_id, device,
    )
    print(f"\n--- FINAL step {final_step} val_loss {val_loss:.4f} "
          f"margin {val_margin:+.4f} reward_acc {val_acc:.2f} ---")
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_dpo_checkpoint(
            policy, optimizer, final_step, cfg, best_val_loss,
            cfg.best_checkpoint_path, cfg.tokenizer_path,
            reference_checkpoint=cfg.sft_checkpoint_path,
        )
        print(f"  final save: new best val_loss {best_val_loss:.4f}")
    save_dpo_checkpoint(
        policy, optimizer, final_step, cfg, best_val_loss,
        cfg.checkpoint_path, cfg.tokenizer_path,
        reference_checkpoint=cfg.sft_checkpoint_path,
    )
    print(f"\ndone. best val_loss {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
