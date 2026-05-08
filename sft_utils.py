"""Stage 3 utilities: masked loss, train step, evaluate, Q&A sampling,
checkpoint I/O. Reuses pretrain_utils where it can.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F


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
