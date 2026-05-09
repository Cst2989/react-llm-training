"""Stage 5 inference utilities: nucleus sampling, streaming generation,
checkpoint loading for chat. Shared by the web server and tests.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Mask out logits whose cumulative softmax falls outside the top_p.

    logits: (B, V) - last-position logits for each sequence in the batch.
    top_p:  float in (0, 1].

    Returns a copy of logits with positions outside the nucleus set to -inf.
    """
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    # Remove tokens whose cumulative probability exceeds top_p. Shift the
    # mask right by one so we always keep the first token that crosses the
    # threshold (this also guarantees the highest-probability token survives).
    cutoff = cum_probs > top_p
    cutoff[..., 1:] = cutoff[..., :-1].clone()
    cutoff[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(dim=-1, index=sorted_idx, src=sorted_logits)
    return out
