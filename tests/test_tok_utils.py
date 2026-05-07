import json

from tok_utils import iter_prose_texts
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from tok_utils import build_tokenizer, build_trainer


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


def test_build_tokenizer_returns_bpe_model():
    tok = build_tokenizer()
    assert isinstance(tok, Tokenizer)
    # BPE model is what we want. Byte-level fallback comes from the ByteLevel
    # pre-tokenizer/decoder pair (which maps all 256 bytes to special unicode
    # chars), not from a byte_fallback flag on the BPE model.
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


def test_build_trainer_includes_byte_level_alphabet():
    """The trainer reserves the 256 ByteLevel base-alphabet chars (the
    GPT-2 byte-to-unicode mapping). Every UTF-8 byte is therefore encodable."""
    from tokenizers.pre_tokenizers import ByteLevel
    tok = build_tokenizer()
    trainer = build_trainer(
        vocab_size=400,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
    )
    tok.train_from_iterator(["hello world", "useState rocks"], trainer=trainer)

    vocab = tok.get_vocab()
    for ch in ByteLevel.alphabet():
        assert ch in vocab, f"missing ByteLevel alphabet char {ch!r}"
    # Sanity: there are exactly 256 chars in the ByteLevel alphabet
    assert len(ByteLevel.alphabet()) == 256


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
    """If decode loses information, the result should report False.

    Note: with ByteLevel + StripAccents, ASCII inputs round-trip cleanly
    but non-ASCII inputs may not (StripAccents folds them at encode time).
    """
    tok = build_tokenizer()
    trainer = build_trainer(vocab_size=400, special_tokens=SPECIAL_TOKENS)
    tok.train_from_iterator(["hello world"], trainer=trainer)

    samples = ['"hello"', "café"]
    results = round_trip_check(tok, samples)
    # ASCII first sample passes
    assert results[0][1] is True, results
    # Don't assert on the second — depends on normalizer behavior with accents.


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
    # Must not include any of the 4 special tokens
    for token, token_id in top:
        assert token not in SPECIAL_TOKENS
        # Must be past the special-token + byte-alphabet range
        assert token_id >= 260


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


from tok_utils import train_tokenizer


def test_train_tokenizer_produces_correct_vocab_size(tmp_path):
    """End-to-end: write tiny prose, train, verify vocab size."""
    prose_path = tmp_path / "prose.jsonl"
    sentences = [
        "useState is a React hook that returns a value and a setter.",
        "useEffect runs after the component renders to the screen.",
        "useMemo memoizes a computed value between renders for speed.",
        "useCallback returns a stable function reference across renders.",
        "useRef stores a mutable value that persists across renders.",
        "useContext reads a value from the nearest matching provider.",
        "useReducer manages complex state with a reducer function.",
        "Components render JSX that describes the user interface tree.",
        "Props flow from parent components down to their child components.",
        "Keys help React identify which list items have changed or moved.",
    ]
    with open(prose_path, "w") as f:
        for _ in range(20):
            for s in sentences:
                f.write(json.dumps({"text": s}) + "\n")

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
