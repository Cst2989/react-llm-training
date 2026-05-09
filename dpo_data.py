"""Stage 4 data pipeline: DPO record loading, encoding (chosen + rejected
sequences with response masks), padding, train/val split, batch sampler.
"""
from __future__ import annotations

import json
import random

import torch
from tokenizers import Tokenizer


def encode_dpo_record(
    record: dict,
    tokenizer: Tokenizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode one preference triple into two full sequences and two masks.

    Returns (chosen_input_ids, chosen_mask, rejected_input_ids, rejected_mask).

    Each *_input_ids is the full sequence:
        [<bos>, prompt_tokens, response_tokens, <eos>]

    Each *_mask is 1 over the response tokens + <eos>, 0 over <bos> + prompt.
    The mask tells get_response_logprobs which positions to sum log-probs over.

    Note: unlike SFT, we do NOT shift here. The shift happens inside
    get_response_logprobs.
    """
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    assert bos_id is not None and eos_id is not None, (
        "tokenizer is missing <bos>/<eos>"
    )

    prompt_ids = tokenizer.encode(record["prompt"]).ids
    chosen_ids = tokenizer.encode(record["chosen"]).ids
    rejected_ids = tokenizer.encode(record["rejected"]).ids

    def _build(response_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        full = [bos_id] + prompt_ids + response_ids + [eos_id]
        full_t = torch.tensor(full, dtype=torch.int64)
        mask = torch.zeros_like(full_t)
        # Response starts right after <bos> + prompt
        response_start = 1 + len(prompt_ids)
        mask[response_start:] = 1
        return full_t, mask

    chosen_input_ids, chosen_mask = _build(chosen_ids)
    rejected_input_ids, rejected_mask = _build(rejected_ids)
    return chosen_input_ids, chosen_mask, rejected_input_ids, rejected_mask


def load_dpo_records(
    dpo_path: str,
    tokenizer_path: str,
    val_fraction: float,
    seed: int,
    context_length: int,
) -> tuple[list, list]:
    """Read dpo.jsonl, encode each preference triple, split with fixed seed.

    Returns (train_records, val_records). Each record is a 4-tuple
    (chosen_input_ids, chosen_mask, rejected_input_ids, rejected_mask).
    """
    tokenizer = Tokenizer.from_file(tokenizer_path)
    encoded: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with open(dpo_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            c_ids, c_mask, r_ids, r_mask = encode_dpo_record(record, tokenizer)
            if len(c_ids) > context_length:
                c_ids = c_ids[:context_length]
                c_mask = c_mask[:context_length]
            if len(r_ids) > context_length:
                r_ids = r_ids[:context_length]
                r_mask = r_mask[:context_length]
            encoded.append((c_ids, c_mask, r_ids, r_mask))

    rng = random.Random(seed)
    indices = list(range(len(encoded)))
    rng.shuffle(indices)
    split = int(len(encoded) * (1 - val_fraction))
    train = [encoded[i] for i in indices[:split]]
    val = [encoded[i] for i in indices[split:]]
    return train, val
