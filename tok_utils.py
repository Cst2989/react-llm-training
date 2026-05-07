"""Utilities for Stage 1 tokenizer training: prose streaming, tokenizer/trainer
factories, and sanity-check helpers."""
import json
import random
from pathlib import Path
from typing import Iterator

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.normalizers import NFC, Sequence as NormalizerSequence, StripAccents
from tokenizers.pre_tokenizers import ByteLevel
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

    Uses GPT-2-style ByteLevel pre-tokenization + decoder. ByteLevel maps
    every UTF-8 byte to a special unicode char (e.g. space becomes 'Ġ'),
    which preserves whitespace through encode/decode and gives byte-level
    fallback for free. The pre-tokenizer's regex splits on whitespace and
    punctuation, so BPE merges never cross those boundaries — matching the
    DESIGN_1 intent.

    The ByteLevel decoder reverses the mapping at decode time, so any
    encoded sequence round-trips back to the original string.
    """
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.normalizer = NormalizerSequence([NFC(), StripAccents()])
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer


def build_trainer(vocab_size: int, special_tokens: list[str]) -> BpeTrainer:
    """Construct a BPE trainer.

    Special tokens are reserved at IDs 0..len(special_tokens)-1 in the order
    given. Then ByteLevel.alphabet() (the 256 byte-mapped unicode chars) is
    added as the initial alphabet so every UTF-8 byte is encodable. BPE
    merges fill the remaining vocab slots.
    """
    return BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=ByteLevel.alphabet(),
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


def round_trip_check(
    tokenizer: Tokenizer, samples: list[str]
) -> list[tuple[str, bool, str]]:
    """Encode each sample, decode it, return (original, passed, decoded).

    Passes when decoded == original. The normalizer (NFC + StripAccents)
    runs at encode time, so non-ASCII inputs may not round-trip exactly.
    The Stage 0 format filter rejects non-ASCII, so this only affects
    pathological test inputs.
    """
    results = []
    for text in samples:
        ids = tokenizer.encode(text).ids
        decoded = tokenizer.decode(ids)
        results.append((text, decoded == text, decoded))
    return results


def first_merged_tokens(
    tokenizer: Tokenizer, n: int = 20
) -> list[tuple[str, int]]:
    """Return the first n merge tokens by ID, skipping specials and byte alphabet.

    BPE assigns IDs in merge order, and merge order is roughly frequency order
    on the training corpus. The first 260 IDs are reserved (4 special tokens +
    256 ByteLevel base-alphabet chars from initial_alphabet). The first n IDs
    after that are the most-frequently-merged sub-words from the corpus.
    """
    vocab = tokenizer.get_vocab()  # dict[str, int]
    # Sort by ID, skip the first 260 (specials + byte alphabet)
    by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    merged = [(tok, tid) for tok, tid in by_id if tid >= 260]
    return merged[:n]


def token_stats_for_sft(
    tokenizer: Tokenizer,
    sft_path: str,
    sample_size: int = 100,
    seed: int = 42,
) -> dict[str, int | float]:
    """Sample SFT records, encode each as `prompt + response`, return stats.

    Returns a dict with keys: sample_size, mean, max, min, p95.
    Stage 3 will need to truncate any record whose token count exceeds the
    context length (256), so max is the load-bearing number.
    """
    records = []
    with open(sft_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    n = min(sample_size, len(records))
    rng = random.Random(seed)
    sampled = rng.sample(records, n)

    counts = []
    for rec in sampled:
        full = rec["prompt"] + rec["response"]
        ids = tokenizer.encode(full).ids
        counts.append(len(ids))

    counts.sort()
    return {
        "sample_size": n,
        "mean": sum(counts) / n if n else 0,
        "max": counts[-1] if counts else 0,
        "min": counts[0] if counts else 0,
        "p95": counts[max(0, int(n * 0.95) - 1)] if counts else 0,
    }


def train_tokenizer(
    prose_path: str,
    output_path: str,
    vocab_size: int = 8192,
) -> Tokenizer:
    """Build, train, and save a BPE tokenizer per DESIGN_1.

    Returns the trained tokenizer (also saved to output_path).
    """
    tokenizer = build_tokenizer()
    trainer = build_trainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)
    tokenizer.train_from_iterator(iter_prose_texts(prose_path), trainer=trainer)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)
    return tokenizer
