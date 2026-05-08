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


def load_sft_records(
    sft_path: str,
    tokenizer_path: str,
    val_fraction: float,
    seed: int,
    context_length: int,
) -> tuple[list, list]:
    """Read sft.jsonl, encode each record, split 90/10 with a fixed seed.

    Truncates any encoded record longer than context_length on the right
    (preserving the prompt + as much of the response as fits, plus <eos>).

    Returns (train_records, val_records) where each record is a tuple
    (input_ids, target_ids, loss_mask) of int64 tensors.
    """
    tokenizer = Tokenizer.from_file(tokenizer_path)

    encoded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with open(sft_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            input_ids, target_ids, loss_mask = encode_sft_record(record, tokenizer)
            # context_length is over the FULL sequence (input_ids + 1 == full).
            # input_ids/target_ids/loss_mask are length full-1, so cap at
            # context_length - 1.
            cap = context_length - 1
            if len(input_ids) > cap:
                input_ids = input_ids[:cap]
                target_ids = target_ids[:cap]
                loss_mask = loss_mask[:cap]
            encoded.append((input_ids, target_ids, loss_mask))

    rng = random.Random(seed)
    indices = list(range(len(encoded)))
    rng.shuffle(indices)
    split = int(len(encoded) * (1 - val_fraction))
    train_idx = indices[:split]
    val_idx = indices[split:]

    train = [encoded[i] for i in train_idx]
    val = [encoded[i] for i in val_idx]
    return train, val


def pad_batch(
    records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a list of variable-length records to (B, max_len).

    Padded positions in input_ids and target_ids get pad_id. Padded
    positions in loss_mask get 0 so they don't contribute to the loss.
    """
    max_len = max(len(r[0]) for r in records)
    B = len(records)

    input_ids = torch.full((B, max_len), pad_id, dtype=torch.int64)
    target_ids = torch.full((B, max_len), pad_id, dtype=torch.int64)
    loss_mask = torch.zeros((B, max_len), dtype=torch.int64)

    for i, (inp, tgt, mask) in enumerate(records):
        L = len(inp)
        input_ids[i, :L] = inp
        target_ids[i, :L] = tgt
        loss_mask[i, :L] = mask

    return input_ids, target_ids, loss_mask


def get_sft_batch(
    records: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    batch_size: int,
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `batch_size` records uniformly at random and pad to a batch.

    For epoch-style iteration, callers should shuffle the records list
    once per epoch and slice into chunks of size batch_size; this function
    is convenient when you just want a random batch (eval, smoke).
    """
    indices = torch.randint(0, len(records), (batch_size,)).tolist()
    chosen = [records[i] for i in indices]
    input_ids, target_ids, loss_mask = pad_batch(chosen, pad_id)
    return input_ids.to(device), target_ids.to(device), loss_mask.to(device)
