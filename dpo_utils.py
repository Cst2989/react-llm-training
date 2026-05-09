"""Stage 4 utilities: response log-prob extraction, DPO loss, train step,
evaluate, checkpoint I/O.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_response_logprobs(
    model,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Sum of log-probs of response tokens under the model.

    input_ids:     (B, T) int64 - full sequence including <bos>, prompt, response, <eos>
    response_mask: (B, T) int or float - 1 over response + <eos>, 0 elsewhere

    Returns: (B,) float tensor where each entry is the sum of log P(token_t)
    for all response positions in that row.

    The standard next-token-prediction shift is applied internally:
        logits[..., t, :] predicts input_ids[..., t+1]
    """
    logits = model(input_ids)
    # Shift to align: logits[:, :-1, :] predicts input_ids[:, 1:]
    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    mask = response_mask[:, 1:].to(logits.dtype)

    log_probs = F.log_softmax(logits, dim=-1)
    # Pick the log-prob of the actual target token at each position
    token_logprobs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logprobs * mask).sum(dim=-1)
