"""Stage 3 data pipeline: SFT record loading, encoding with loss mask,
padding, train/val split, batch sampler.
"""
from __future__ import annotations

import json
import random
from typing import Iterable

import torch
from tokenizers import Tokenizer


def encode_sft_record(
    record: dict,
    tokenizer: Tokenizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode one Q&A record into (input_ids, target_ids, loss_mask).

    Layout:
        full = [<bos>, prompt_tokens..., response_tokens..., <eos>]
        input_ids  = full[:-1]
        target_ids = full[1:]
        loss_mask  = 1 where target_ids[i] is a response token or <eos>,
                     0 where target_ids[i] is a prompt token

    The mask makes SFT different from pretraining: only response tokens
    contribute to the loss. The model conditions on the question and is
    judged only on the answer.
    """
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    assert bos_id is not None and eos_id is not None, (
        "tokenizer is missing <bos>/<eos>"
    )

    prompt_ids = tokenizer.encode(record["prompt"]).ids
    response_ids = tokenizer.encode(record["response"]).ids

    full = [bos_id] + prompt_ids + response_ids + [eos_id]
    full_t = torch.tensor(full, dtype=torch.int64)

    input_ids = full_t[:-1]
    target_ids = full_t[1:]

    # The loss mask is over target_ids positions. Position i in
    # target_ids corresponds to full[i+1]. We want mask=1 wherever
    # full[i+1] is a response token or <eos>, otherwise 0.
    response_start_in_full = 1 + len(prompt_ids)  # position of first response token in `full`
    # In target_ids (which is full[1:]), that position becomes
    # response_start_in_full - 1.
    response_start_in_target = response_start_in_full - 1

    loss_mask = torch.zeros_like(target_ids)
    loss_mask[response_start_in_target:] = 1

    return input_ids, target_ids, loss_mask
