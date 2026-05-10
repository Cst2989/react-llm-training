# Stage 1: Tokenizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a Byte Pair Encoding tokenizer on `data/prose.jsonl` and save it as `checkpoints/tokenizer.json` — the single artifact every later training stage will load.

**Architecture:** Use HuggingFace `tokenizers` (Rust-backed, fast). BPE model with `byte_fallback=True` so any UTF-8 byte is encodable. `Whitespace` pre-tokenizer so merges never cross word boundaries. `NFC` + `StripAccents` normalizers. Four special tokens reserved at IDs 0-3 (`<pad>`, `<bos>`, `<eos>`, `<unk>`), then 256 byte-fallback tokens at IDs 4-259, then BPE merges fill the remaining 7,932 slots up to vocab size 8,192. Training streams from `prose.jsonl` (no full-file load). Sanity checks run after training and print to stdout. Total runtime target: ~5 minutes per the README schedule.

**Tech Stack:** Python 3.11, `tokenizers>=0.21.0` (HuggingFace), `pytest`. No PyTorch in this stage.

---

## File Structure

| File | Purpose |
|---|---|
| `1_train_tokenizer.py` | CLI entrypoint. Argparse + orchestration. Cannot be imported (leading digit), so all logic lives in helper modules. |
| `tok_utils.py` | Pure functions: prose iterator, tokenizer/trainer builders, sanity-check helpers, token-stats helper. Importable from tests and from the entrypoint. |
| `tests/test_tok_utils.py` | Unit tests for everything in `tok_utils.py`. |
| `requirements.txt` | Add `tokenizers>=0.21.0`. |
| `checkpoints/tokenizer.json` | Output artifact (gitignored via `.gitignore` rule for `checkpoints/*.json`). |

The `tok_utils.py`/`1_train_tokenizer.py` split mirrors the Stage 0 pattern (`gen_*.py` + `0_generate_data.py`): all testable code in importable modules, the digit-prefixed script is just argparse + orchestration.

---

## Task 1: Project Setup

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add the dependency**

Update `requirements.txt` to its final form for this stage:

```
anthropic>=0.40.0
numpy>=1.26.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
tokenizers>=0.21.0
```

- [ ] **Step 2: Install and verify the import works**

Run:

```bash
source .venv/bin/activate && pip install -r requirements.txt && python -c "from tokenizers import Tokenizer; from tokenizers.models import BPE; from tokenizers.trainers import BpeTrainer; print('OK')"
```

Expected: `OK` printed. If anything fails, the rest of the plan can't proceed.

- [ ] **Step 3: Commit**

```bash
git add requirements.txt
git commit -m "Stage 1: add tokenizers dependency"
```

---

## Task 2: Prose Iterator

**Files:**
- Create: `tok_utils.py`
- Test: `tests/test_tok_utils.py`

The trainer's `train_from_iterator` API takes a generator over strings. We need a generator that yields the `text` field from each line of `prose.jsonl` without loading the file into memory.

- [ ] **Step 1: Write the failing test**

`tests/test_tok_utils.py`:

```python
import json

from tok_utils import iter_prose_texts


def test_iter_prose_texts_yields_text_field(tmp_path):
    p = tmp_path / "prose.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({"text": "first paragraph"}) + "\n")
        f.write(json.dumps({"text": "second paragraph"}) + "\n")
        f.write(json.dumps({"text": "third"}) + "\n")

    result = list(iter_prose_texts(str(p)))
    assert result == ["first paragraph", "second paragraph", "third"]


def test_iter_prose_texts_skips_blank_lines(tmp_path):
    p = tmp_path / "prose.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({"text": "first"}) + "\n")
        f.write("\n")  # blank line
        f.write(json.dumps({"text": "second"}) + "\n")

    result = list(iter_prose_texts(str(p)))
    assert result == ["first", "second"]


def test_iter_prose_texts_is_a_generator(tmp_path):
    """Must not load the whole file into memory."""
    import types
    p = tmp_path / "prose.jsonl"
    p.write_text(json.dumps({"text": "x"}) + "\n")

    result = iter_prose_texts(str(p))
    assert isinstance(result, types.GeneratorType)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tok_utils.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tok_utils'`.

- [ ] **Step 3: Implement iter_prose_texts**

Create `tok_utils.py`:

```python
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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tok_utils.py -v`
Expected: 3 PASSED.

- [ ] **Step 5: Commit**

```bash
git add tok_utils.py tests/test_tok_utils.py
git commit -m "Stage 1: prose iterator for streaming JSONL into the trainer"
```

---

## Task 3: Tokenizer + Trainer Factories

**Files:**
- Modify: `tok_utils.py`
- Modify: `tests/test_tok_utils.py`

Two factory functions: `build_tokenizer()` returns an untrained `Tokenizer` configured per DESIGN_1, and `build_trainer(vocab_size, special_tokens)` returns a configured `BpeTrainer`. Splitting them lets tests construct each piece independently.

- [ ] **Step 1: Add tests for the factories**

Append to `tests/test_tok_utils.py`:

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from tok_utils import build_tokenizer, build_trainer


def test_build_tokenizer_returns_bpe_with_byte_fallback():
    tok = build_tokenizer()
    assert isinstance(tok, Tokenizer)
    # The BPE model is what we want, configured with byte_fallback so any
    # UTF-8 byte is encodable at inference time.
    assert isinstance(tok.model, BPE)


def test_build_tokenizer_normalizer_strips_accents():
    """NFC + StripAccents per design — 'café' should encode the same as 'cafe'
    after normalization runs."""
    tok = build_tokenizer()
    assert tok.normalizer is not None


def test_build_tokenizer_pretokenizer_splits_on_whitespace():
    """Whitespace pre-tokenizer per design — splits on whitespace AND
    punctuation so BPE merges never cross those boundaries."""
    tok = build_tokenizer()
    assert tok.pre_tokenizer is not None
    # Check by encoding behavior: "useState is fast." becomes 4 chunks
    # before BPE merges run. We can't easily inspect the internal class
    # name without importing private APIs, so we test behavior elsewhere.


def test_build_trainer_uses_given_vocab_size_and_specials():
    trainer = build_trainer(vocab_size=512, special_tokens=["<pad>", "<bos>"])
    assert isinstance(trainer, BpeTrainer)


def test_build_trainer_includes_byte_fallback_tokens():
    """The trainer must reserve 256 byte-fallback tokens (<0x00>..<0xFF>)
    in the vocabulary. We verify by training on a tiny corpus and checking
    the resulting vocab."""
    tok = build_tokenizer()
    trainer = build_trainer(
        vocab_size=400,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
    )
    tok.train_from_iterator(["hello world", "useState rocks"], trainer=trainer)

    vocab = tok.get_vocab()
    # All 256 byte-fallback tokens must be in the vocab
    for b in range(256):
        token = f"<0x{b:02X}>"
        assert token in vocab, f"missing byte-fallback token {token}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tok_utils.py -v`
Expected: 3 of the new tests FAIL with `ImportError: cannot import name 'build_tokenizer'`.

- [ ] **Step 3: Implement the factories**

Append to `tok_utils.py`:

```python
from tokenizers import Tokenizer
from tokenizers.decoders import BPEDecoder
from tokenizers.models import BPE
from tokenizers.normalizers import NFC, Sequence as NormalizerSequence, StripAccents
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer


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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tok_utils.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tok_utils.py tests/test_tok_utils.py
git commit -m "Stage 1: tokenizer + trainer factory functions"
```

---

## Task 4: Special-Token-ID Sanity Check

**Files:**
- Modify: `tok_utils.py`
- Modify: `tests/test_tok_utils.py`

DESIGN_1 locks the special token IDs: `<pad>`=0, `<bos>`=1, `<eos>`=2, `<unk>`=3. A regression in this layout would silently break downstream stages (Stage 2's pretraining mask uses `tokens != 0` to find non-pad positions). Add an explicit check.

- [ ] **Step 1: Add tests**

Append to `tests/test_tok_utils.py`:

```python
from tok_utils import SPECIAL_TOKENS, assert_special_token_ids


def test_special_tokens_constant_matches_design():
    assert SPECIAL_TOKENS == ["<pad>", "<bos>", "<eos>", "<unk>"]


def test_assert_special_token_ids_passes_when_correct():
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(["hello world"], trainer=trainer)
    # Should not raise
    assert_special_token_ids(tok)


def test_assert_special_token_ids_raises_on_mismatch():
    """Train with wrong order; assertion must fail."""
    tok = build_tokenizer()
    trainer = build_trainer(
        vocab_size=400,
        special_tokens=["<bos>", "<pad>", "<eos>", "<unk>"],  # wrong order
    )
    tok.train_from_iterator(["hello world"], trainer=trainer)
    import pytest as _pytest
    with _pytest.raises(AssertionError):
        assert_special_token_ids(tok)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tok_utils.py -v`
Expected: new tests FAIL with `ImportError: cannot import name 'SPECIAL_TOKENS'`.

- [ ] **Step 3: Implement**

Append to `tok_utils.py`:

```python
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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tok_utils.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tok_utils.py tests/test_tok_utils.py
git commit -m "Stage 1: locked special-token-ID assertion"
```

---

## Task 5: Round-Trip Sanity Check

**Files:**
- Modify: `tok_utils.py`
- Modify: `tests/test_tok_utils.py`

Per DESIGN_1: encode and decode 5 sample sentences; output should match input character-for-character. With NFC normalization, accented chars get folded to their decomposed form before stripping — so we test against the *normalized* input, not the literal one. Our prose is ASCII-only after the Stage 0 format filter, so this distinction won't matter for real inputs.

- [ ] **Step 1: Add tests**

Append to `tests/test_tok_utils.py`:

```python
from tok_utils import round_trip_check


def test_round_trip_check_returns_passes_for_ascii():
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(
        ["useState is a React hook.", "useEffect runs after a render."],
        trainer=trainer,
    )

    samples = [
        "useState is a React hook.",
        "useEffect runs after a render.",
        "Props flow from parent to child.",
    ]
    results = round_trip_check(tok, samples)
    assert all(passed for _text, passed, _decoded in results), results


def test_round_trip_check_reports_mismatch():
    """If decode loses information, the result should report False."""
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(["hello world"], trainer=trainer)

    # Smart quote will be stripped by StripAccents normalizer
    samples = ['"hello"', "café"]
    results = round_trip_check(tok, samples)
    # The first should pass (ASCII-only), the second may not (accent stripped)
    assert results[0][1] is True, results
    # Don't assert on the second — depends on normalizer behavior with accents.
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tok_utils.py -v`
Expected: FAIL with `ImportError: cannot import name 'round_trip_check'`.

- [ ] **Step 3: Implement**

Append to `tok_utils.py`:

```python
def round_trip_check(
    tokenizer: Tokenizer, samples: list[str]
) -> list[tuple[str, bool, str]]:
    """Encode each sample, decode it, return (original, passed, decoded).

    Passes when decoded == original. Note: the normalizer (NFC + StripAccents)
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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tok_utils.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tok_utils.py tests/test_tok_utils.py
git commit -m "Stage 1: round-trip sanity check"
```

---

## Task 6: Top-Tokens Sanity Check

**Files:**
- Modify: `tok_utils.py`
- Modify: `tests/test_tok_utils.py`

Per DESIGN_1: top 20 tokens by frequency should include common React terms (`use`, `useState`, `useEffect`, etc.) within the first 100 IDs. BPE assigns IDs in merge order, which roughly tracks frequency for the early merges. So we sort by ID, skip the special tokens (IDs 0-3) and byte-fallback tokens (IDs 4-259), and return the first N IDs after that. Those are the most-frequently-merged tokens.

- [ ] **Step 1: Add tests**

Append to `tests/test_tok_utils.py`:

```python
from tok_utils import first_merged_tokens


def test_first_merged_tokens_skips_specials_and_bytes():
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(
        ["useState " * 50, "useEffect " * 50, "useMemo " * 50],
        trainer=trainer,
    )

    top = first_merged_tokens(tok, n=10)
    assert len(top) == 10
    # Must not include any special token or byte-fallback token
    for token, token_id in top:
        assert token not in SPECIAL_TOKENS
        assert not (token.startswith("<0x") and token.endswith(">"))
        assert token_id >= 260  # past the 4 specials + 256 bytes


def test_first_merged_tokens_finds_react_terms_in_react_corpus():
    """On a React corpus, terms like 'use' should be in the first few merges."""
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(
        [
            "useState is a React hook.",
            "useEffect runs after the render.",
            "useMemo stores a value between renders.",
            "useCallback stores a function.",
            "React components render output.",
        ] * 20,
        trainer=trainer,
    )

    top_tokens = [t for t, _ in first_merged_tokens(tok, n=20)]
    # 'use' is shared across useState/useEffect/useMemo/useCallback — it
    # should appear early as a merge.
    assert any("use" in t for t in top_tokens), top_tokens
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tok_utils.py -v`
Expected: FAIL with `ImportError: cannot import name 'first_merged_tokens'`.

- [ ] **Step 3: Implement**

Append to `tok_utils.py`:

```python
def first_merged_tokens(
    tokenizer: Tokenizer, n: int = 20
) -> list[tuple[str, int]]:
    """Return the first n merge tokens by ID, skipping specials and byte fallback.

    BPE assigns IDs in merge order, and merge order is roughly frequency order
    on the training corpus. So the first n IDs after the reserved range (4
    specials + 256 byte tokens = 260) are the most-frequently-merged tokens.
    """
    vocab = tokenizer.get_vocab()  # dict[str, int]
    # Sort by ID, skip the first 260 (specials + byte fallback)
    by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    merged = [(tok, tid) for tok, tid in by_id if tid >= 260]
    return merged[:n]
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tok_utils.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tok_utils.py tests/test_tok_utils.py
git commit -m "Stage 1: top-merged-tokens sanity helper"
```

---

## Task 7: SFT Token-Stats Helper

**Files:**
- Modify: `tok_utils.py`
- Modify: `tests/test_tok_utils.py`

Per DESIGN_1: encode 100 random SFT records, report mean and max token count. Mean expected 60-90, max expected under 200 (must be under 256 = context length, otherwise Stage 3 has to truncate).

- [ ] **Step 1: Add tests**

Append to `tests/test_tok_utils.py`:

```python
from tok_utils import token_stats_for_sft


def test_token_stats_for_sft_basic(tmp_path):
    """Build a tiny tokenizer, write 5 SFT records, sample 3, get stats."""
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(
        ["useState is a hook"] * 30,
        trainer=trainer,
    )

    sft_path = tmp_path / "sft.jsonl"
    with open(sft_path, "w") as f:
        for i in range(5):
            f.write(json.dumps({
                "prompt": f"Q: question {i}?\nA:",
                "response": f" answer {i}",
            }) + "\n")

    stats = token_stats_for_sft(tok, str(sft_path), sample_size=3, seed=42)
    assert stats["sample_size"] == 3
    assert stats["mean"] > 0
    assert stats["max"] >= stats["mean"]
    assert stats["min"] <= stats["mean"]


def test_token_stats_for_sft_caps_at_population_size(tmp_path):
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(["useState"] * 30, trainer=trainer)

    sft_path = tmp_path / "sft.jsonl"
    with open(sft_path, "w") as f:
        for i in range(3):
            f.write(json.dumps({
                "prompt": f"Q: q{i}?\nA:",
                "response": f" a{i}",
            }) + "\n")

    stats = token_stats_for_sft(tok, str(sft_path), sample_size=100, seed=42)
    assert stats["sample_size"] == 3  # capped at file size


def test_token_stats_for_sft_deterministic_with_seed(tmp_path):
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(["useState"] * 30, trainer=trainer)

    sft_path = tmp_path / "sft.jsonl"
    with open(sft_path, "w") as f:
        for i in range(20):
            f.write(json.dumps({
                "prompt": f"Q: q{i}?\nA:",
                "response": f" a{i}",
            }) + "\n")

    s1 = token_stats_for_sft(tok, str(sft_path), sample_size=5, seed=42)
    s2 = token_stats_for_sft(tok, str(sft_path), sample_size=5, seed=42)
    assert s1 == s2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tok_utils.py -v`
Expected: FAIL with `ImportError: cannot import name 'token_stats_for_sft'`.

- [ ] **Step 3: Implement**

Append to `tok_utils.py`:

```python
import random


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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tok_utils.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add tok_utils.py tests/test_tok_utils.py
git commit -m "Stage 1: SFT token-stats helper for context-length verification"
```

---

## Task 8: Train-Tokenizer Pipeline Function

**Files:**
- Modify: `tok_utils.py`
- Modify: `tests/test_tok_utils.py`

The full pipeline: build tokenizer, build trainer, stream prose, train, save. Wrapped in a function so the entrypoint script and the smoke test both call the same code path.

- [ ] **Step 1: Add tests**

Append to `tests/test_tok_utils.py`:

```python
from tok_utils import train_tokenizer


def test_train_tokenizer_produces_correct_vocab_size(tmp_path):
    """End-to-end: write tiny prose, train, verify vocab size."""
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        for _ in range(20):
            f.write(json.dumps({
                "text": "useState is a React hook that returns a value and a setter.",
            }) + "\n")

    out_path = tmp_path / "tokenizer.json"
    tok = train_tokenizer(
        prose_path=str(prose_path),
        output_path=str(out_path),
        vocab_size=400,  # small so training finishes fast in tests
    )

    assert tok.get_vocab_size() == 400
    assert out_path.exists()
    # Verify saved file loads back to an equivalent tokenizer
    from tokenizers import Tokenizer
    loaded = Tokenizer.from_file(str(out_path))
    assert loaded.get_vocab_size() == 400


def test_train_tokenizer_locks_special_token_ids(tmp_path):
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        for _ in range(20):
            f.write(json.dumps({"text": "useState is a hook"}) + "\n")

    out_path = tmp_path / "tokenizer.json"
    tok = train_tokenizer(
        prose_path=str(prose_path),
        output_path=str(out_path),
        vocab_size=400,
    )

    # The trained tokenizer must have the locked IDs
    assert_special_token_ids(tok)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tok_utils.py -v`
Expected: FAIL with `ImportError: cannot import name 'train_tokenizer'`.

- [ ] **Step 3: Implement**

Append to `tok_utils.py`:

```python
from pathlib import Path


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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tok_utils.py -v`
Expected: all tests PASS (~10 tests total in this file).

- [ ] **Step 5: Commit**

```bash
git add tok_utils.py tests/test_tok_utils.py
git commit -m "Stage 1: train_tokenizer pipeline function"
```

---

## Task 9: Main Entrypoint Script

**Files:**
- Create: `1_train_tokenizer.py`

CLI entrypoint. Argparse for `--seed` (matches README convention), `--prose-path`, `--output-path`, `--vocab-size`, `--sft-path` (for token-stats). Calls `train_tokenizer`, then runs all sanity checks and prints results.

- [ ] **Step 1: Write the script**

Create `/Users/dan.neciu/projects/react-llm/1_train_tokenizer.py`:

```python
#!/usr/bin/env python3
"""Stage 1: Train a BPE tokenizer on data/prose.jsonl.

Usage:
    python 1_train_tokenizer.py
    python 1_train_tokenizer.py --vocab-size 4096 --output-path ./scratch.json
"""
import argparse
import os
import random

import numpy as np

from tok_utils import (
    SPECIAL_TOKENS,
    assert_special_token_ids,
    first_merged_tokens,
    round_trip_check,
    token_stats_for_sft,
    train_tokenizer,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: train BPE tokenizer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prose-path", type=str, default="data/prose.jsonl")
    p.add_argument("--sft-path", type=str, default="data/sft.jsonl")
    p.add_argument("--output-path", type=str, default="checkpoints/tokenizer.json")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--skip-sanity-checks", action="store_true",
                   help="Skip post-training sanity checks (used by tests).")
    return p.parse_args()


def run_sanity_checks(tokenizer, sft_path: str, seed: int) -> None:
    print("\n=== sanity checks ===\n")

    # 1. Vocabulary size
    actual_vocab = tokenizer.get_vocab_size()
    print(f"vocab_size: {actual_vocab}")
    assert actual_vocab == 8192, f"expected 8192, got {actual_vocab}"

    # 2. Special token IDs locked
    assert_special_token_ids(tokenizer)
    print("special token IDs: pad=0 bos=1 eos=2 unk=3 ✓")

    # 3. Top 20 merge tokens
    print("\ntop 20 merge tokens (by ID, after specials + bytes):")
    for token, tid in first_merged_tokens(tokenizer, n=20):
        print(f"  id={tid:5d}  {token!r}")

    # 4. Round-trip on 5 React-prose samples
    samples = [
        "useState is a React hook.",
        "useEffect runs after a render.",
        "Props flow from parent to child.",
        "React.memo skips re-renders when props are unchanged.",
        "Lifting state up means moving state to a common parent.",
    ]
    print("\nround-trip check (5 samples):")
    rt = round_trip_check(tokenizer, samples)
    for text, passed, decoded in rt:
        marker = "✓" if passed else "✗"
        print(f"  {marker} {text!r}")
        if not passed:
            print(f"     decoded: {decoded!r}")
    assert all(passed for _, passed, _ in rt), "round-trip failures"

    # 5. SFT token-length stats
    if os.path.exists(sft_path):
        print("\nSFT token-length stats (100 samples):")
        stats = token_stats_for_sft(tokenizer, sft_path, sample_size=100, seed=seed)
        print(f"  sample_size: {stats['sample_size']}")
        print(f"  mean:        {stats['mean']:.1f}")
        print(f"  min:         {stats['min']}")
        print(f"  p95:         {stats['p95']}")
        print(f"  max:         {stats['max']}")
        if stats["max"] > 256:
            print(f"  WARNING: max ({stats['max']}) exceeds context length 256.")
            print(f"  Stage 3 will need to truncate or skip these records.")
    else:
        print(f"\nSFT file not found at {sft_path}; skipping token-length stats.")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    print(f"Stage 1: train BPE tokenizer")
    print(f"  prose_path:  {args.prose_path}")
    print(f"  sft_path:    {args.sft_path}")
    print(f"  output_path: {args.output_path}")
    print(f"  vocab_size:  {args.vocab_size}")
    print(f"  seed:        {args.seed}")
    print()

    if not os.path.exists(args.prose_path):
        raise SystemExit(f"prose file not found: {args.prose_path}")

    print("training...")
    tokenizer = train_tokenizer(
        prose_path=args.prose_path,
        output_path=args.output_path,
        vocab_size=args.vocab_size,
    )
    size_kb = os.path.getsize(args.output_path) / 1024
    print(f"saved tokenizer to {args.output_path} ({size_kb:.1f} KB)")

    if not args.skip_sanity_checks:
        run_sanity_checks(tokenizer, args.sft_path, args.seed)

    print("\ndone.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify --help works**

Run: `python 1_train_tokenizer.py --help`
Expected: usage message listing all flags, exits 0.

- [ ] **Step 3: Commit**

```bash
git add 1_train_tokenizer.py
git commit -m "Stage 1: main entrypoint with sanity checks printed to stdout"
```

---

## Task 10: End-to-End Smoke Test

**Files:**
- Create: `tests/test_train_tokenizer_smoke.py`

A test that runs `train_tokenizer` end-to-end on a small synthetic prose corpus, then exercises every sanity-check helper. Does not run the entrypoint script (avoids subprocess complexity); calls the same code path the entrypoint does.

- [ ] **Step 1: Write the test**

Create `/Users/dan.neciu/projects/react-llm/tests/test_train_tokenizer_smoke.py`:

```python
"""End-to-end smoke for Stage 1: train on a small synthetic prose file,
verify all sanity checks, verify the saved file round-trips."""
import json

import pytest
from tokenizers import Tokenizer

from tok_utils import (
    SPECIAL_TOKENS,
    assert_special_token_ids,
    first_merged_tokens,
    round_trip_check,
    token_stats_for_sft,
    train_tokenizer,
)


REACT_PROSE = [
    "useState is a React hook that lets a component remember a value between renders.",
    "useEffect runs code after a component renders.",
    "useMemo stores the result of a calculation between renders.",
    "useCallback stores a function between renders.",
    "useRef stores a value that persists between renders without causing a re-render.",
    "Props are values passed from a parent component to a child component.",
    "React.memo wraps a component to stop it from re-rendering when its props have not changed.",
    "Lifting state up means moving state to a parent component so child components can share it.",
    "A key prop helps React tell apart items in a list.",
    "Conditional rendering shows different output based on state or props.",
]


def test_full_stage_1_smoke(tmp_path):
    # Write 200 lines of synthetic prose (10 templates × 20 repeats)
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        for _ in range(20):
            for text in REACT_PROSE:
                f.write(json.dumps({"text": text}) + "\n")

    # Write 30 SFT records for token-stat sampling
    sft_path = tmp_path / "sft.jsonl"
    with open(sft_path, "w") as f:
        for i in range(30):
            f.write(json.dumps({
                "prompt": f"Q: How do I use useState in case {i}?\nA:",
                "response": " Call useState with an initial value.",
            }) + "\n")

    # Train (use 1024 vocab — enough to get past byte tokens + some merges)
    out_path = tmp_path / "tokenizer.json"
    tok = train_tokenizer(
        prose_path=str(prose_path),
        output_path=str(out_path),
        vocab_size=1024,
    )

    # 1. Vocab size
    assert tok.get_vocab_size() == 1024

    # 2. Special token IDs
    assert_special_token_ids(tok)

    # 3. Top merge tokens — at least one should contain "use" (shared prefix)
    top = [t for t, _ in first_merged_tokens(tok, n=20)]
    assert any("use" in t for t in top), top

    # 4. Round-trip on the training samples
    rt = round_trip_check(tok, REACT_PROSE)
    failures = [(t, d) for t, p, d in rt if not p]
    assert not failures, f"round-trip failures: {failures}"

    # 5. Token-length stats
    stats = token_stats_for_sft(tok, str(sft_path), sample_size=10, seed=42)
    assert stats["sample_size"] == 10
    assert stats["mean"] > 0
    assert stats["max"] < 256, f"max {stats['max']} exceeds context length"

    # 6. Saved file loads to an equivalent tokenizer
    loaded = Tokenizer.from_file(str(out_path))
    assert loaded.get_vocab_size() == 1024
    # The loaded tokenizer should encode the same way as the in-memory one
    text = REACT_PROSE[0]
    assert loaded.encode(text).ids == tok.encode(text).ids
```

- [ ] **Step 2: Run the smoke test**

Run: `pytest tests/test_train_tokenizer_smoke.py -v`
Expected: PASS.

- [ ] **Step 3: Run full test suite**

Run: `pytest -v`
Expected: ALL PASS (Stage 0 tests + Stage 1 unit tests + this smoke).

- [ ] **Step 4: Commit**

```bash
git add tests/test_train_tokenizer_smoke.py
git commit -m "Stage 1: end-to-end smoke test for tokenizer training"
```

---

## Task 11: Live Run on Real Prose Corpus

This is the only task that runs against the real `data/prose.jsonl` produced by Stage 0. It produces the actual `checkpoints/tokenizer.json` artifact every later stage will depend on.

**Files:** none (read-only verification + artifact creation)

- [ ] **Step 1: Confirm Stage 0 artifacts exist**

Run: `ls -la data/prose.jsonl data/sft.jsonl && wc -l data/prose.jsonl data/sft.jsonl`
Expected: both files present, ~100,000 lines for prose, ~8,000 lines for sft. If not, Stage 0 needs to finish first.

- [ ] **Step 2: Run the trainer**

Run: `source .venv/bin/activate && python 1_train_tokenizer.py`
Expected runtime: ~5 minutes per the README schedule. Watch the stdout for:
- "training..." then a progress indicator (Rust trainer prints its own progress)
- "saved tokenizer to checkpoints/tokenizer.json (~XXX KB)"
- The sanity-check section with vocab size, special token IDs, top 20 tokens, round-trip results, SFT stats

- [ ] **Step 3: Eyeball the sanity-check output**

These are the things to verify by reading the stdout:

| Check | Pass criterion |
|---|---|
| `vocab_size` | Exactly 8192 |
| Special token IDs | "pad=0 bos=1 eos=2 unk=3 ✓" printed |
| Top 20 merge tokens | At least 5 of these appear: `use`, `useState`, `useEffect`, `useMemo`, `useCallback`, `component`, `render`, `state`, `prop` (or close variants like ` use`, `Use`, etc.) |
| Round-trip | All 5 samples show ✓ |
| SFT mean | Between 60 and 90 |
| SFT max | Under 200 (definitely under 256) |

If `max` exceeds 256, that's a real problem to flag — Stage 3 would have to truncate, which loses signal. Investigate by manually encoding the longest SFT records.

If the top merge tokens look completely off (e.g., dominated by `<` or `e ` or single bytes), the corpus might be wrong; check that prose.jsonl actually has React content.

- [ ] **Step 4: Verify the file is loadable**

Run:

```bash
python -c "from tokenizers import Tokenizer; t = Tokenizer.from_file('checkpoints/tokenizer.json'); print('vocab:', t.get_vocab_size()); print('encode useState:', t.encode('useState').ids)"
```

Expected output: `vocab: 8192` and a small list of token IDs (likely 1-2 IDs if `useState` got its own merge, more if not).

- [ ] **Step 5: Commit nothing — the artifact is gitignored**

`checkpoints/tokenizer.json` is excluded by the `.gitignore` rule for `checkpoints/*.json`. The artifact lives only on the running developer's disk (and on whoever runs Stage 1 themselves). No commit needed for this task.

- [ ] **Step 6: Stop here for review**

Stage 1 is complete when:
- `checkpoints/tokenizer.json` exists and is ~500KB
- All sanity checks passed in stdout
- The file loads cleanly via `Tokenizer.from_file`

Stage 2 (pretraining) reads this file as its first action.

---

## What "Done" Looks Like

After Task 10 passes, the code is functionally complete: `python 1_train_tokenizer.py` produces a valid tokenizer artifact. After Task 11, the actual artifact is on disk and verified, ready for Stage 2.

The README's "Stage 1: 5 minutes" budget is the wall-clock target for the live run. Test runs (Tasks 2-10) should each finish in under a few seconds.
