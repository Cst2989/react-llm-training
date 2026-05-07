"""Utilities for Stage 1 tokenizer training: prose streaming, tokenizer/trainer
factories, and sanity-check helpers."""
import json
from typing import Iterator


def iter_prose_texts(path: str) -> Iterator[str]:
    """Stream the `text` field from each line of a JSONL prose file.

    A generator, not a list. Used by the BPE trainer's train_from_iterator API.
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)["text"]
