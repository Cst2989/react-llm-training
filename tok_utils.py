"""Utilities for Stage 1 tokenizer training: prose streaming, tokenizer/trainer
factories, and sanity-check helpers."""
import json
from typing import Iterator

from tokenizers import Tokenizer
from tokenizers.decoders import BPEDecoder
from tokenizers.models import BPE
from tokenizers.normalizers import NFC, Sequence as NormalizerSequence, StripAccents
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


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


def build_tokenizer() -> Tokenizer:
    """Construct an untrained BPE tokenizer configured per DESIGN_1.

    - BPE model with byte_fallback so any UTF-8 byte is encodable.
    - NFC + StripAccents normalizers (cheap insurance; corpus is ASCII anyway).
    - Whitespace pre-tokenizer: splits on whitespace and punctuation so BPE
      merges never cross those boundaries.
    - BPEDecoder for round-trip decoding.
    """
    tokenizer = Tokenizer(BPE(unk_token="<unk>", byte_fallback=True))
    tokenizer.normalizer = NormalizerSequence([NFC(), StripAccents()])
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.decoder = BPEDecoder()
    return tokenizer


def build_trainer(vocab_size: int, special_tokens: list[str]) -> BpeTrainer:
    """Construct a BPE trainer.

    Special tokens are reserved at IDs 0..len(special_tokens)-1 in the order
    given. After them, 256 byte-fallback tokens (<0x00>..<0xFF>) get IDs
    len(special_tokens)..len(special_tokens)+255. BPE merges fill the rest.
    """
    byte_tokens = [f"<0x{b:02X}>" for b in range(256)]
    return BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens + byte_tokens,
        show_progress=False,
    )


# Locked by DESIGN_1: pad=0 so masked positions are easy to find via tokens != 0.
SPECIAL_TOKENS: list[str] = ["<pad>", "<bos>", "<eos>", "<unk>"]


def assert_special_token_ids(tokenizer: Tokenizer) -> None:
    """Verify the four special tokens land at the IDs DESIGN_1 specifies.

    Raises AssertionError on any mismatch. Stage 2's pretraining loop relies
    on pad having ID 0; downstream stages rely on bos/eos/unk being at 1/2/3.
    """
    expected = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for token, expected_id in expected.items():
        actual_id = tokenizer.token_to_id(token)
        assert actual_id == expected_id, (
            f"{token} got ID {actual_id}, expected {expected_id}"
        )
