"""Pretrain-specific helpers: optimizer setup, LR schedule, sampling,
NaN watchdog, checkpoint I/O.

Separated from model.py because Stages 3, 4, 5 reuse the architecture
but not the pretraining loop.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

from data_utils import get_batch
from model import RMSNorm


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
) -> torch.optim.AdamW:
    """Two parameter groups: weight matrices get weight decay; RMSNorm
    scales and any biases do not. Standard for LLM training.
    """
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for module in model.modules():
        if isinstance(module, RMSNorm):
            no_decay_params.append(module.weight)
        elif isinstance(module, (nn.Linear, nn.Embedding)):
            decay_params.append(module.weight)
            if isinstance(module, nn.Linear) and module.bias is not None:
                no_decay_params.append(module.bias)

    # Deduplicate while preserving order — tied embeddings appear twice.
    seen = set()
    decay_params = [p for p in decay_params if not (id(p) in seen or seen.add(id(p)))]
    seen = set()
    no_decay_params = [p for p in no_decay_params if not (id(p) in seen or seen.add(id(p)))]

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=betas,
    )


def cosine_lr_with_warmup(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup then cosine decay.

    - step in [0, warmup_steps]: lr = max_lr * step / warmup_steps
    - step in (warmup_steps, max_steps]: cosine from max_lr down to min_lr
    - step > max_steps: clamped to min_lr
    """
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cos_factor


@torch.no_grad()
def generate(
    model,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int = 40,
) -> torch.Tensor:
    """Autoregressive generation with temperature + top-k sampling.

    prompt: (batch, prompt_len) int64
    Returns: (batch, prompt_len + max_new_tokens) int64

    If the running sequence exceeds context_length, only the last
    context_length tokens are fed to the model on each step.
    """
    model.eval()
    out = prompt.clone()
    context_len = model.cfg.context_length

    for _ in range(max_new_tokens):
        x = out[:, -context_len:]
        logits = model(x)
        # Last position's distribution
        logits = logits[:, -1, :] / max(temperature, 1e-8)

        # Top-k filtering
        if top_k > 0:
            v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        out = torch.cat([out, next_tok], dim=1)

    return out


def save_checkpoint(
    model,
    optimizer,
    step: int,
    config,
    best_val_loss: float,
    path: str,
    tokenizer_path: str,
) -> None:
    """Write a checkpoint dict to disk per DESIGN_2 format."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "config": asdict(config),
            "tokenizer_path": tokenizer_path,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model,
    optimizer,
) -> tuple[int, float]:
    """Restore model and optimizer state from a checkpoint.

    Returns (step, best_val_loss). Caller is responsible for the model
    architecture matching the one in the checkpoint.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["step"], ckpt["best_val_loss"]


def do_train_step(
    model,
    optimizer,
    cfg,
    tokens: torch.Tensor,
    device: str,
    batches_override=None,
) -> tuple[float, float]:
    """One optimizer step with gradient accumulation and clipping.

    Returns (loss_value, grad_norm). The loss is the average across the
    accumulated micro-batches.

    `batches_override`: for tests, a pre-fetched (x, y) tuple to use
    instead of sampling. When set, grad_accum_steps is forced to 1.
    """
    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    n_accum = 1 if batches_override is not None else cfg.grad_accum_steps

    for _ in range(n_accum):
        if batches_override is not None:
            x, y = batches_override
        else:
            x, y = get_batch(tokens, cfg.batch_size, cfg.context_length, device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, cfg.vocab_size), y.view(-1),
        )
        accum_loss += loss.item()
        (loss / n_accum).backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return accum_loss / n_accum, grad_norm.item()


@torch.no_grad()
def evaluate(model, val_tokens: torch.Tensor, cfg, device: str) -> float:
    """Run cfg.eval_iters validation batches; return mean cross-entropy."""
    model.eval()
    losses: list[float] = []
    for _ in range(cfg.eval_iters):
        x, y = get_batch(val_tokens, cfg.batch_size, cfg.context_length, device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, cfg.vocab_size), y.view(-1),
        )
        losses.append(loss.item())
    return float(sum(losses) / len(losses))
