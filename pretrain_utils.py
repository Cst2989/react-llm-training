"""Pretrain-specific helpers: optimizer setup, LR schedule, sampling,
NaN watchdog, checkpoint I/O.

Separated from model.py because Stages 3, 4, 5 reuse the architecture
but not the pretraining loop.
"""
from __future__ import annotations

import torch
import torch.nn as nn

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
