"""Stage 3 utilities: masked loss, train step, evaluate, Q&A sampling,
checkpoint I/O. Reuses pretrain_utils where it can.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sft_data import get_sft_batch


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy averaged over positions where mask == 1.

    logits:  (B, T, V)
    targets: (B, T) int64
    mask:    (B, T) int64 (or bool)

    Padding and prompt tokens (mask == 0) don't contribute. If the entire
    mask is zero, returns 0 to avoid divide-by-zero.
    """
    B, T, V = logits.shape
    per_token = F.cross_entropy(
        logits.view(-1, V),
        targets.view(-1),
        reduction="none",
    )
    flat_mask = mask.view(-1).to(per_token.dtype)
    denom = flat_mask.sum()
    if denom.item() == 0:
        return torch.tensor(0.0, device=logits.device)
    return (per_token * flat_mask).sum() / denom


def do_sft_train_step(
    model,
    optimizer,
    cfg,
    records: list,
    pad_id: int,
    device: str,
    batches_override=None,
) -> tuple[float, float]:
    """One optimizer step with gradient accumulation and clipping.

    `records` is the full list of encoded SFT records to sample from.
    `batches_override`: for tests, a pre-built (x, y, mask) tuple to use
    instead of sampling. When set, grad_accum_steps is forced to 1.

    Returns (loss_value, grad_norm).
    """
    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    n_accum = 1 if batches_override is not None else cfg.grad_accum_steps

    for _ in range(n_accum):
        if batches_override is not None:
            x, y, mask = batches_override
        else:
            x, y, mask = get_sft_batch(records, cfg.batch_size, pad_id, device)
        logits = model(x)
        loss = masked_cross_entropy(logits, y, mask)
        accum_loss += loss.item()
        (loss / n_accum).backward()

    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return accum_loss / n_accum, grad_norm.item()


@torch.no_grad()
def evaluate_sft(
    model,
    val_records: list,
    cfg,
    pad_id: int,
    device: str,
    eval_iters: int = 20,
) -> float:
    """Mean masked cross-entropy across `eval_iters` random val batches."""
    model.eval()
    losses: list[float] = []
    for _ in range(eval_iters):
        x, y, mask = get_sft_batch(val_records, cfg.batch_size, pad_id, device)
        logits = model(x)
        losses.append(masked_cross_entropy(logits, y, mask).item())
    return float(sum(losses) / len(losses))
