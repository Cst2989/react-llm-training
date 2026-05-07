"""Data pipeline shared between Stage 2 (pretraining) and Stage 3 (SFT).

Two responsibilities for now:
1. Encode the prose corpus to a 1D token tensor and cache it to disk.
2. Sample random fixed-length windows from that tensor (the get_batch
   function below).
"""
import json
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer


def encode_prose_to_tokens(
    prose_path: str,
    tokenizer_path: str,
    output_path: str,
) -> torch.Tensor:
    """Encode every paragraph in prose.jsonl to a 1D int64 tensor.

    Each paragraph is wrapped with <bos> at the start and <eos> at the end
    (so the model learns sequence boundaries), then all sequences are
    concatenated into one long tensor.

    The tensor is saved to output_path. On subsequent calls, if
    output_path exists, it is loaded directly and returned without
    re-encoding.
    """
    if os.path.exists(output_path):
        return torch.load(output_path, map_location="cpu", weights_only=False)

    tokenizer = Tokenizer.from_file(tokenizer_path)
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    assert bos_id is not None and eos_id is not None, "tokenizer missing <bos>/<eos>"

    all_ids: list[int] = []
    with open(prose_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line)["text"]
            ids = tokenizer.encode(text).ids
            all_ids.append(bos_id)
            all_ids.extend(ids)
            all_ids.append(eos_id)

    tokens = torch.tensor(all_ids, dtype=torch.int64)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(tokens, output_path)
    return tokens


def split_train_val(
    prose_path: str,
    tokenizer_path: str,
    train_path: str,
    val_path: str,
    val_fraction: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split prose.jsonl into train (first 1-val_fraction) and val
    (last val_fraction) by line index, encode each half independently,
    save both to disk.

    Returns (train_tokens, val_tokens). On re-runs, if both cache files
    exist, they're loaded from disk without re-encoding.
    """
    if os.path.exists(train_path) and os.path.exists(val_path):
        return (
            torch.load(train_path, map_location="cpu", weights_only=False),
            torch.load(val_path, map_location="cpu", weights_only=False),
        )

    tokenizer = Tokenizer.from_file(tokenizer_path)
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")

    with open(prose_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    n_val = max(1, int(len(lines) * val_fraction))
    train_lines = lines[:-n_val]
    val_lines = lines[-n_val:]

    def _encode(lines: list[str]) -> torch.Tensor:
        ids: list[int] = []
        for line in lines:
            text = json.loads(line)["text"]
            ids.append(bos_id)
            ids.extend(tokenizer.encode(text).ids)
            ids.append(eos_id)
        return torch.tensor(ids, dtype=torch.int64)

    train_tokens = _encode(train_lines)
    val_tokens = _encode(val_lines)

    Path(train_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(train_tokens, train_path)
    torch.save(val_tokens, val_path)
    return train_tokens, val_tokens


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a (batch_size, context_length) input/target pair.

    Each row is a window into the flat token tensor. The target is the
    input shifted by one — the model predicts each next token.
    """
    n = len(tokens)
    starts = torch.randint(0, n - context_length - 1, (batch_size,))
    x = torch.stack([tokens[s : s + context_length] for s in starts])
    y = torch.stack([tokens[s + 1 : s + context_length + 1] for s in starts])
    return x.to(device), y.to(device)
