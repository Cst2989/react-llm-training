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

    # Train. The synthetic corpus is tiny (10 unique sentences × 20 repeats),
    # so BPE caps out around 486 unique tokens — enough to get past byte
    # tokens + a few hundred merges for the sanity checks below.
    out_path = tmp_path / "tokenizer.json"
    tok = train_tokenizer(
        prose_path=str(prose_path),
        output_path=str(out_path),
        vocab_size=486,
    )

    # 1. Vocab size
    assert tok.get_vocab_size() == 486

    # 2. Special token IDs
    assert_special_token_ids(tok)

    # 3. Top merge tokens — at least one should contain "use" (shared prefix)
    top = [t for t, _ in first_merged_tokens(tok, n=50)]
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
    assert loaded.get_vocab_size() == 486
    # The loaded tokenizer should encode the same way as the in-memory one
    text = REACT_PROSE[0]
    assert loaded.encode(text).ids == tok.encode(text).ids
