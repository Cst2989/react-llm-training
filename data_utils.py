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
