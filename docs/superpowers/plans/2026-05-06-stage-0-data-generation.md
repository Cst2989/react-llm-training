# Stage 0: Synthetic Data Generation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a resumable Python script that uses the Anthropic API to generate three datasets — `prose.jsonl` (~100K paragraphs), `sft.jsonl` (~8K Q&A pairs), `dpo.jsonl` (~2.5K preference triples) — for downstream stages of the react-tiny-llm project.

**Architecture:** Single entrypoint `0_generate_data.py` orchestrates three pipelines (prose → SFT → DPO). Pure utilities (filters, postprocessing, JSONL I/O, response parsing) live in importable helper modules so they can be unit-tested. The API client uses `AsyncAnthropic` with `asyncio.Semaphore(8)` for bounded concurrency, prompt caching on the static system prompt (huge cost savings — same system prompt is sent thousands of times), and `output_config.format` json_schema to guarantee valid JSON. State persists to disk as append-only JSONL; resume = count existing lines and continue.

**Tech Stack:** Python 3.11+, `anthropic` SDK (with `AsyncAnthropic`), `pytest` for tests. No HuggingFace, no PyTorch (those come in later stages). The model defaults to `claude-sonnet-4-6` (the design lists Sonnet as a valid choice and it produces ~2× more data per dollar than Opus while still meeting the "constrained vocabulary, simple style" bar; configurable in `Config`).

---

## File Structure

Files this plan creates or modifies:

| File | Purpose |
|---|---|
| `requirements.txt` | Pin dependencies (`anthropic`, `pytest`) |
| `.gitignore` | Exclude generated data, checkpoints, caches |
| `gen_config.py` | `Config` dataclass + `TOPICS` manifest (importable; the spirit of "Config at the top of each script" — `0_generate_data.py` re-exports it) |
| `gen_prompts.py` | System and user prompt constants for prose / SFT / DPO generation |
| `gen_filters.py` | `length_filter`, `vocabulary_filter`, `format_filter`, `validate_record` |
| `gen_io.py` | `count_lines`, `append_record`, `shuffle_file` |
| `gen_postprocess.py` | `format_sft_record`, `format_dpo_record` |
| `gen_sample.py` | `weighted_topic_choice`, `sample_sft_for_dpo` |
| `gen_response.py` | `extract_json_array` — strips markdown fences, parses JSON arrays from API responses |
| `gen_api.py` | `AnthropicGenerator` class — async batched API calls with prompt caching and structured output |
| `gen_pipeline.py` | `generate_prose`, `generate_sft`, `generate_dpo` — orchestrate one pipeline each |
| `0_generate_data.py` | CLI entrypoint; orchestrates all three pipelines, final shuffle |
| `tests/__init__.py` | Empty (pytest discovery) |
| `tests/test_*.py` | One per helper module |
| `data/` | Output directory (created on first run; gitignored) |

`0_generate_data.py` itself starts with a digit, so it cannot be imported as a Python module. That's why testable code lives in `gen_*.py` modules — `0_generate_data.py` imports from them and only contains CLI parsing and orchestration glue.

---

## Cost Note

The design budgets $10–20 across all three datasets. With prompt caching, ~3,300 prose calls (each returning 30 paragraphs) at Sonnet pricing should land in roughly that range *if the system prompt is properly cached*. Verify after the first 100 calls by checking `usage.cache_read_input_tokens` is non-zero on the second-and-later calls. If cache reads are zero, something is invalidating the prefix — see the silent-invalidator audit in step 11.

---

## Task 1: Project Scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `tests/__init__.py`

- [ ] **Step 1: Write requirements.txt**

```
anthropic>=0.40.0
pytest>=8.0.0
```

- [ ] **Step 2: Write .gitignore**

```
__pycache__/
*.pyc
.pytest_cache/
.venv/
venv/
.env
data/*.jsonl
checkpoints/*.pt
checkpoints/*.json
.DS_Store
```

- [ ] **Step 3: Create empty tests/__init__.py**

Empty file — just enables `pytest` discovery.

- [ ] **Step 4: Install dependencies and verify pytest works**

Run: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pytest --version`
Expected: `pytest 8.x.x` printed.

- [ ] **Step 5: Commit**

```bash
git add requirements.txt .gitignore tests/__init__.py
git commit -m "Stage 0: project scaffolding (deps, gitignore, test dir)"
```

---

## Task 2: Config Dataclass and Topic Manifest

**Files:**
- Create: `gen_config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

`tests/test_config.py`:

```python
import math
from gen_config import Config, TOPICS


def test_topics_sum_to_one():
    total = sum(TOPICS.values())
    assert math.isclose(total, 1.0, abs_tol=1e-6), f"TOPICS sum to {total}, not 1.0"


def test_topics_nonempty_and_positive():
    assert len(TOPICS) > 0
    for name, weight in TOPICS.items():
        assert isinstance(name, str)
        assert weight > 0


def test_config_has_required_fields():
    cfg = Config()
    assert cfg.model.startswith("claude-")
    assert cfg.prose_target > 0
    assert cfg.sft_target > 0
    assert cfg.dpo_target > 0
    assert cfg.batch_size > 0
    assert 0 < cfg.temperature <= 1.0
    assert cfg.max_concurrency > 0
    assert cfg.seed == 42  # Default per shared conventions in README


def test_config_paths_default():
    cfg = Config()
    assert cfg.prose_path.endswith("prose.jsonl")
    assert cfg.sft_path.endswith("sft.jsonl")
    assert cfg.dpo_path.endswith("dpo.jsonl")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gen_config'`.

- [ ] **Step 3: Implement gen_config.py**

```python
"""Configuration and topic manifest for Stage 0 data generation.

The Config dataclass holds all hyperparameters. Topic weights are fixed
across runs; they sum to 1.0 so they can be used directly with random.choices.
"""
from dataclasses import dataclass, field


# Topic distribution per DESIGN_0. Weights must sum to 1.0.
TOPICS: dict[str, float] = {
    "useState": 0.10,
    "useEffect": 0.15,           # Highest because it's the most discussed
    "useMemo": 0.05,
    "useCallback": 0.05,
    "useRef": 0.04,
    "useContext": 0.04,
    "useReducer": 0.03,
    "components_props": 0.10,
    "jsx_basics": 0.06,
    "rendering": 0.08,           # When and why components re-render
    "lifting_state": 0.04,
    "controlled_inputs": 0.04,
    "lists_and_keys": 0.04,
    "conditional_rendering": 0.04,
    "memoization": 0.06,
    "common_mistakes": 0.08,
}


@dataclass
class Config:
    # Model and API settings
    model: str = "claude-sonnet-4-6"
    temperature: float = 0.8       # Within design's 0.7-0.9 range
    max_concurrency: int = 8       # Concurrent in-flight API calls

    # Per-batch sizes
    batch_size: int = 30           # Records requested per API call (design: 20-50)
    dpo_batch_size: int = 25       # Slightly smaller; DPO output is larger per item

    # Target dataset sizes
    prose_target: int = 100_000
    sft_target: int = 8_000
    dpo_target: int = 2_500

    # Output paths
    prose_path: str = "data/prose.jsonl"
    sft_path: str = "data/sft.jsonl"
    dpo_path: str = "data/dpo.jsonl"

    # Reproducibility (matches README convention)
    seed: int = 42

    # Retry settings for malformed responses (structured output should make this rare)
    max_parse_retries: int = 3
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_config.py tests/test_config.py
git commit -m "Stage 0: Config dataclass and topic manifest"
```

---

## Task 3: Length Filter

**Files:**
- Create: `gen_filters.py`
- Test: `tests/test_filters.py`

- [ ] **Step 1: Write the failing test**

`tests/test_filters.py`:

```python
from gen_filters import paragraph_length_ok, qa_length_ok


def test_paragraph_length_accepts_in_range():
    text = "useState is a React hook. It returns a value and a setter. " * 2
    assert paragraph_length_ok(text)


def test_paragraph_length_rejects_too_short():
    assert not paragraph_length_ok("Short.")


def test_paragraph_length_rejects_too_long():
    long_text = "useState is a React hook. " * 50  # well over 500 chars
    assert not paragraph_length_ok(long_text)


def test_paragraph_length_boundaries():
    # 50 chars should pass, 49 should fail
    assert not paragraph_length_ok("a" * 49)
    assert paragraph_length_ok("a" * 50)
    assert paragraph_length_ok("a" * 500)
    assert not paragraph_length_ok("a" * 501)


def test_qa_length_accepts_normal():
    q = "What is useState?"
    a = "useState is a React hook that lets a component remember a value between renders."
    assert qa_length_ok(q, a)


def test_qa_length_rejects_answer_shorter_than_question():
    q = "How do I prevent a component from re-rendering when props have not changed and the state stays the same?"
    a = "Use memo."
    assert not qa_length_ok(q, a)


def test_qa_length_rejects_answer_too_long():
    q = "What is useState?"
    a = "x" * 601
    assert not qa_length_ok(q, a)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_filters.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gen_filters'`.

- [ ] **Step 3: Implement length filters in gen_filters.py**

```python
"""Quality filters applied before writing each generated record.

Three filters per design: length, vocabulary banlist, format.
Each returns True if the record passes, False otherwise.
"""

# Per DESIGN_0
PARAGRAPH_MIN_LEN = 50
PARAGRAPH_MAX_LEN = 500
ANSWER_MAX_LEN = 600


def paragraph_length_ok(text: str) -> bool:
    """Reject paragraphs under 50 or over 500 characters."""
    return PARAGRAPH_MIN_LEN <= len(text) <= PARAGRAPH_MAX_LEN


def qa_length_ok(question: str, answer: str) -> bool:
    """Reject Q&A pairs where the answer is shorter than the question or longer than 600 chars."""
    if len(answer) > ANSWER_MAX_LEN:
        return False
    if len(answer) < len(question):
        return False
    return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_filters.py -v`
Expected: 7 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_filters.py tests/test_filters.py
git commit -m "Stage 0: length filters for prose and Q&A"
```

---

## Task 4: Vocabulary Filter

**Files:**
- Modify: `gen_filters.py`
- Modify: `tests/test_filters.py`

- [ ] **Step 1: Add failing tests for vocabulary filter**

Append to `tests/test_filters.py`:

```python
from gen_filters import vocabulary_ok


def test_vocabulary_accepts_clean_text():
    assert vocabulary_ok("useState is a React hook for component state.")


def test_vocabulary_rejects_banlisted_word():
    assert not vocabulary_ok("You can leverage useState to manage state.")
    assert not vocabulary_ok("useState lets you utilize component state.")
    assert not vocabulary_ok("This is a robust solution.")


def test_vocabulary_case_insensitive():
    assert not vocabulary_ok("Leverage useState.")
    assert not vocabulary_ok("UTILIZE useState.")


def test_vocabulary_only_matches_whole_words():
    # "lets" should not falsely match the banlisted "let's"
    assert vocabulary_ok("useState lets you store values.")
    # The phrase "let's" is banlisted
    assert not vocabulary_ok("let's look at useState.")


def test_vocabulary_rejects_phrases():
    assert not vocabulary_ok("In this article we cover useState.")
    assert not vocabulary_ok("As mentioned, useState returns a tuple.")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_filters.py -v`
Expected: 5 new tests FAIL with `ImportError: cannot import name 'vocabulary_ok'`.

- [ ] **Step 3: Implement vocabulary_ok in gen_filters.py**

Append to `gen_filters.py`:

```python
import re

# Words and phrases we never want in the corpus (per DESIGN_0).
# We match whole words case-insensitively; phrases match as substrings.
BANNED_WORDS = {
    "leverage", "utilize", "robust", "comprehensive", "seamlessly",
}
BANNED_PHRASES = {
    "in this article", "as mentioned", "let's", "we'll",
}

_BANNED_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in BANNED_WORDS) + r")\b",
    re.IGNORECASE,
)


def vocabulary_ok(text: str) -> bool:
    """Reject text containing any banlisted word or phrase."""
    if _BANNED_WORD_RE.search(text):
        return False
    lowered = text.lower()
    for phrase in BANNED_PHRASES:
        if phrase in lowered:
            return False
    return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_filters.py -v`
Expected: all 12 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add gen_filters.py tests/test_filters.py
git commit -m "Stage 0: vocabulary banlist filter"
```

---

## Task 5: Format Filter and Top-Level Validator

**Files:**
- Modify: `gen_filters.py`
- Modify: `tests/test_filters.py`

- [ ] **Step 1: Add failing tests for format filter and validators**

Append to `tests/test_filters.py`:

```python
from gen_filters import format_ok, validate_paragraph, validate_qa


def test_format_accepts_plain_text():
    assert format_ok("useState is a React hook.")


def test_format_rejects_markdown_fences():
    assert not format_ok("Use ```useState()``` to get state.")
    assert not format_ok("```js\nuseState()\n```")


def test_format_rejects_html():
    assert not format_ok("Use <code>useState</code> for state.")
    assert not format_ok("State is <b>important</b>.")


def test_format_rejects_non_ascii_quotes():
    # Smart quotes
    assert not format_ok("useState is a “hook”.")
    assert not format_ok("It’s a hook.")


def test_validate_paragraph_combines_all_filters():
    good = "useState is a React hook. It lets a component remember a value between renders. The setter triggers a re-render."
    ok, reason = validate_paragraph(good)
    assert ok, reason

    too_short, reason = validate_paragraph("Short.")
    assert not too_short
    assert "length" in reason.lower()

    bad_vocab, reason = validate_paragraph(
        "useState lets you leverage component state. " * 2
    )
    assert not bad_vocab
    assert "vocab" in reason.lower()

    bad_format, reason = validate_paragraph(
        "Use `useState()` to manage state in your component carefully."
    )
    # Backticks are not in our format ban list (only triple-backtick fences are);
    # this should pass length and format. Let's instead test markdown fences:
    bad_format, reason = validate_paragraph(
        "useState is a hook ```js\nuseState()\n``` for state, used widely in React apps."
    )
    assert not bad_format
    assert "format" in reason.lower()


def test_validate_qa_combines_all_filters():
    q = "What is useState?"
    a = "useState is a React hook that returns a value and a setter function for that value."
    ok, reason = validate_qa(q, a)
    assert ok, reason

    bad_a = "leverage useState in your component for state management benefits."
    not_ok, reason = validate_qa(q, bad_a)
    assert not not_ok
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_filters.py -v`
Expected: 6 new tests FAIL.

- [ ] **Step 3: Implement format_ok and validators in gen_filters.py**

Append to `gen_filters.py`:

```python
# Non-ASCII smart quotes that the model may emit.
_BAD_QUOTES = ("“", "”", "‘", "’")
_HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]*>")


def format_ok(text: str) -> bool:
    """Reject text with markdown code fences, HTML tags, or non-ASCII quotes."""
    if "```" in text:
        return False
    if _HTML_TAG_RE.search(text):
        return False
    for q in _BAD_QUOTES:
        if q in text:
            return False
    return True


def validate_paragraph(text: str) -> tuple[bool, str]:
    """Return (passed, reason). Reason is empty when passed."""
    if not paragraph_length_ok(text):
        return False, "length"
    if not vocabulary_ok(text):
        return False, "vocab"
    if not format_ok(text):
        return False, "format"
    return True, ""


def validate_qa(question: str, answer: str) -> tuple[bool, str]:
    """Return (passed, reason)."""
    if not qa_length_ok(question, answer):
        return False, "length"
    if not vocabulary_ok(question) or not vocabulary_ok(answer):
        return False, "vocab"
    if not format_ok(question) or not format_ok(answer):
        return False, "format"
    return True, ""
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_filters.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add gen_filters.py tests/test_filters.py
git commit -m "Stage 0: format filter and validate_paragraph/validate_qa"
```

---

## Task 6: JSONL I/O Utilities

**Files:**
- Create: `gen_io.py`
- Test: `tests/test_io.py`

- [ ] **Step 1: Write the failing test**

`tests/test_io.py`:

```python
import json
import os
import random
import tempfile
from pathlib import Path

from gen_io import append_record, count_lines, shuffle_file


def test_count_lines_missing_file_returns_zero(tmp_path):
    assert count_lines(str(tmp_path / "does_not_exist.jsonl")) == 0


def test_count_lines_counts_entries(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a":1}\n{"b":2}\n{"c":3}\n')
    assert count_lines(str(p)) == 3


def test_count_lines_ignores_blank_trailing_line(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a":1}\n{"b":2}\n')  # trailing newline produces a blank line
    assert count_lines(str(p)) == 2


def test_append_record_appends_one_per_line(tmp_path):
    p = tmp_path / "out.jsonl"
    append_record(str(p), {"text": "first"})
    append_record(str(p), {"text": "second"})
    lines = p.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == {"text": "first"}
    assert json.loads(lines[1]) == {"text": "second"}


def test_append_record_creates_parent_dir(tmp_path):
    p = tmp_path / "newdir" / "out.jsonl"
    append_record(str(p), {"text": "x"})
    assert p.exists()


def test_shuffle_file_preserves_records(tmp_path):
    p = tmp_path / "f.jsonl"
    records = [{"i": i} for i in range(50)]
    for r in records:
        append_record(str(p), r)

    shuffle_file(str(p), seed=42)

    after = [json.loads(line) for line in p.read_text().splitlines()]
    assert sorted(r["i"] for r in after) == list(range(50))


def test_shuffle_file_is_deterministic_with_seed(tmp_path):
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    for r in [{"i": i} for i in range(20)]:
        append_record(str(p1), r)
        append_record(str(p2), r)

    shuffle_file(str(p1), seed=123)
    shuffle_file(str(p2), seed=123)

    assert p1.read_text() == p2.read_text()


def test_shuffle_file_changes_order(tmp_path):
    p = tmp_path / "f.jsonl"
    original_lines = []
    for i in range(50):
        rec = {"i": i}
        append_record(str(p), rec)
        original_lines.append(json.dumps(rec))

    shuffle_file(str(p), seed=42)
    new_lines = p.read_text().splitlines()
    assert new_lines != original_lines  # extremely unlikely to match


def test_shuffle_file_handles_empty(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    shuffle_file(str(p), seed=1)
    assert p.read_text() == ""
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_io.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gen_io'`.

- [ ] **Step 3: Implement gen_io.py**

```python
"""JSONL append-only writes, line counting, and seeded shuffle."""
import json
import os
import random
from pathlib import Path
from typing import Any


def count_lines(path: str) -> int:
    """Count non-blank lines in a JSONL file. Returns 0 if the file does not exist.

    Used for resumable generation: on startup, the script counts existing lines
    and continues from there.
    """
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def append_record(path: str, record: dict[str, Any]) -> None:
    """Append one JSON record as a single line. Creates parent dirs if needed.

    Append-mode writes mean a crash mid-batch loses at most one batch, not the
    whole run.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True) + "\n")


def shuffle_file(path: str, seed: int) -> None:
    """Shuffle the lines of a JSONL file in-place with a fixed seed.

    Loads all lines into memory; ~40MB prose file is fine. The shuffle is
    deterministic per (seed, original line order).
    """
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if not lines:
        return
    rng = random.Random(seed)
    rng.shuffle(lines)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            if not line.endswith("\n"):
                line += "\n"
            f.write(line)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_io.py -v`
Expected: all 9 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add gen_io.py tests/test_io.py
git commit -m "Stage 0: JSONL append/count/shuffle utilities"
```

---

## Task 7: SFT and DPO Record Post-Processing

**Files:**
- Create: `gen_postprocess.py`
- Test: `tests/test_postprocess.py`

- [ ] **Step 1: Write the failing test**

`tests/test_postprocess.py`:

```python
from gen_postprocess import format_sft_record, format_dpo_record


def test_format_sft_record_uses_template_and_leading_space():
    rec = format_sft_record(
        question="How do I prevent re-renders?",
        answer="Wrap the component with React.memo to skip re-renders when props are unchanged.",
    )
    assert rec == {
        "prompt": "Q: How do I prevent re-renders?\nA:",
        "response": " Wrap the component with React.memo to skip re-renders when props are unchanged.",
    }


def test_format_sft_record_strips_existing_leading_space():
    # If the model's answer already has a leading space, we must not double it.
    rec = format_sft_record(question="Q?", answer=" already spaced")
    assert rec["response"] == " already spaced"


def test_format_sft_record_strips_no_space_input():
    rec = format_sft_record(question="Q?", answer="no space")
    assert rec["response"] == " no space"


def test_format_dpo_record_assembles_triple():
    rec = format_dpo_record(
        prompt="Q: How do I prevent re-renders?\nA:",
        chosen=" Wrap with React.memo.",
        rejected=" Use shouldComponentUpdate in your class component.",
    )
    assert rec == {
        "prompt": "Q: How do I prevent re-renders?\nA:",
        "chosen": " Wrap with React.memo.",
        "rejected": " Use shouldComponentUpdate in your class component.",
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_postprocess.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gen_postprocess'`.

- [ ] **Step 3: Implement gen_postprocess.py**

```python
"""Format raw model output into the JSONL record shapes used by downstream stages.

The SFT chat template is rigid by design: ``Q: <question>\\nA:`` for the prompt,
with the response starting with a leading space. The leading space matters for
BPE tokenization — `` Use`` and ``Use`` are different tokens.
"""


def format_sft_record(question: str, answer: str) -> dict[str, str]:
    """Build an SFT record from a raw question and answer.

    Ensures the response starts with exactly one leading space, regardless of
    whether the model emitted it.
    """
    answer = answer.lstrip()
    return {
        "prompt": f"Q: {question}\nA:",
        "response": f" {answer}",
    }


def format_dpo_record(prompt: str, chosen: str, rejected: str) -> dict[str, str]:
    """Build a DPO triple. Prompt and responses are passed through verbatim."""
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_postprocess.py -v`
Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_postprocess.py tests/test_postprocess.py
git commit -m "Stage 0: SFT and DPO record formatting"
```

---

## Task 8: Topic-Weighted Sampling and SFT Sub-Sampling for DPO

**Files:**
- Create: `gen_sample.py`
- Test: `tests/test_sample.py`

- [ ] **Step 1: Write the failing test**

`tests/test_sample.py`:

```python
import random
from collections import Counter

from gen_config import TOPICS
from gen_sample import sample_sft_for_dpo, weighted_topic_choice


def test_weighted_topic_choice_returns_valid_topic():
    rng = random.Random(0)
    for _ in range(100):
        t = weighted_topic_choice(TOPICS, rng)
        assert t in TOPICS


def test_weighted_topic_choice_distribution_roughly_matches_weights():
    rng = random.Random(42)
    n = 20_000
    counts = Counter(weighted_topic_choice(TOPICS, rng) for _ in range(n))
    # For each topic, the empirical frequency should be within 30% of the weight
    # (loose because we only draw 20K samples).
    for topic, weight in TOPICS.items():
        empirical = counts[topic] / n
        assert abs(empirical - weight) / weight < 0.30, (
            f"{topic}: weight {weight}, empirical {empirical}"
        )


def test_weighted_topic_choice_deterministic_with_seed():
    rng_a = random.Random(7)
    rng_b = random.Random(7)
    a = [weighted_topic_choice(TOPICS, rng_a) for _ in range(50)]
    b = [weighted_topic_choice(TOPICS, rng_b) for _ in range(50)]
    assert a == b


def test_sample_sft_for_dpo_picks_n_records():
    sft = [{"prompt": f"Q: q{i}\nA:", "response": f" a{i}"} for i in range(100)]
    rng = random.Random(0)
    picked = sample_sft_for_dpo(sft, n=10, rng=rng)
    assert len(picked) == 10
    # Subset of input
    for rec in picked:
        assert rec in sft


def test_sample_sft_for_dpo_no_duplicates():
    sft = [{"prompt": f"Q: q{i}\nA:", "response": f" a{i}"} for i in range(100)]
    rng = random.Random(0)
    picked = sample_sft_for_dpo(sft, n=50, rng=rng)
    seen = {rec["prompt"] for rec in picked}
    assert len(seen) == 50


def test_sample_sft_for_dpo_caps_at_population_size():
    sft = [{"prompt": f"Q: q{i}\nA:", "response": f" a{i}"} for i in range(5)]
    rng = random.Random(0)
    picked = sample_sft_for_dpo(sft, n=100, rng=rng)
    assert len(picked) == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sample.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement gen_sample.py**

```python
"""Sampling helpers: topic distribution and SFT-to-DPO subset selection."""
import random
from typing import Any


def weighted_topic_choice(topics: dict[str, float], rng: random.Random) -> str:
    """Pick one topic name with probability equal to its weight.

    Topic weights are expected to sum to ~1.0 but random.choices does not
    require this — it normalizes internally. Pass a seeded random.Random for
    reproducibility.
    """
    names = list(topics.keys())
    weights = list(topics.values())
    return rng.choices(names, weights=weights, k=1)[0]


def sample_sft_for_dpo(
    sft_records: list[dict[str, Any]],
    n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Pick up to n records uniformly without replacement from sft_records.

    The DPO stage produces ~2.5K triples from ~8K SFT pairs — we want a
    reproducible random subset, not the first 2.5K.
    """
    n = min(n, len(sft_records))
    return rng.sample(sft_records, n)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_sample.py -v`
Expected: 6 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_sample.py tests/test_sample.py
git commit -m "Stage 0: topic-weighted sampling and SFT->DPO subset selection"
```

---

## Task 9: API Response JSON Extraction

**Files:**
- Create: `gen_response.py`
- Test: `tests/test_response.py`

- [ ] **Step 1: Write the failing test**

`tests/test_response.py`:

```python
import pytest

from gen_response import ResponseParseError, extract_json_array


def test_extract_clean_array():
    text = '["first paragraph", "second paragraph", "third"]'
    result = extract_json_array(text)
    assert result == ["first paragraph", "second paragraph", "third"]


def test_extract_array_of_objects():
    text = '[{"question": "Q1", "answer": "A1"}, {"question": "Q2", "answer": "A2"}]'
    result = extract_json_array(text)
    assert len(result) == 2
    assert result[0]["question"] == "Q1"


def test_extract_strips_markdown_fences():
    text = "```json\n[\"a\", \"b\"]\n```"
    assert extract_json_array(text) == ["a", "b"]


def test_extract_strips_bare_fences():
    text = "```\n[\"a\", \"b\"]\n```"
    assert extract_json_array(text) == ["a", "b"]


def test_extract_with_leading_text():
    text = 'Here is the array: ["a", "b"]'
    assert extract_json_array(text) == ["a", "b"]


def test_extract_with_trailing_text():
    text = '["a", "b"] (that\'s the array)'
    assert extract_json_array(text) == ["a", "b"]


def test_extract_raises_on_no_array():
    with pytest.raises(ResponseParseError):
        extract_json_array("Sorry, I cannot generate that.")


def test_extract_raises_on_malformed():
    with pytest.raises(ResponseParseError):
        extract_json_array('["a", "b"')  # missing close bracket
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_response.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement gen_response.py**

```python
"""Parse JSON arrays out of Claude's responses.

Even with `output_config.format` json_schema constraining the response, we
defensively handle the case where the model wraps the array in markdown
fences or surrounding prose. This module is a fallback for legacy or
malformed responses.
"""
import json
import re
from typing import Any


class ResponseParseError(ValueError):
    """Raised when no valid JSON array can be extracted from a response."""


# Match the first balanced [...] in a string. JSON arrays are not regular,
# but we only need to find the first '[' and its matching ']' at the same depth.
def _find_first_array(text: str) -> str | None:
    start = text.find("[")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
        else:
            if c == '"':
                in_string = True
            elif c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]
    return None


def extract_json_array(text: str) -> list[Any]:
    """Return a Python list parsed from the first JSON array in `text`.

    Raises ResponseParseError if no valid array can be extracted.
    """
    # Strip common markdown wrappers
    candidate = text.strip()
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
    candidate = re.sub(r"\s*```$", "", candidate)

    array_text = _find_first_array(candidate)
    if array_text is None:
        raise ResponseParseError(f"No JSON array found in response: {text[:200]!r}")
    try:
        result = json.loads(array_text)
    except json.JSONDecodeError as e:
        raise ResponseParseError(f"Failed to parse JSON: {e}; text={array_text[:200]!r}")
    if not isinstance(result, list):
        raise ResponseParseError(f"Expected list, got {type(result).__name__}")
    return result
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_response.py -v`
Expected: 8 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_response.py tests/test_response.py
git commit -m "Stage 0: robust JSON-array extraction from API responses"
```

---

## Task 10: Prompt Templates

**Files:**
- Create: `gen_prompts.py`
- Test: `tests/test_prompts.py`

The system prompts must be **byte-stable** across calls — anything that varies (N, topic) goes in the user message. This is what makes prompt caching pay off.

- [ ] **Step 1: Write the failing test**

`tests/test_prompts.py`:

```python
from gen_prompts import (
    DPO_SYSTEM,
    DPO_USER_TEMPLATE,
    PROSE_SYSTEM,
    PROSE_USER_TEMPLATE,
    SFT_SYSTEM,
    SFT_USER_TEMPLATE,
)


def test_system_prompts_are_static_strings():
    # System prompts must NOT contain template placeholders — caching depends on
    # the exact bytes being identical across all calls of the same type.
    for name, prompt in [
        ("PROSE_SYSTEM", PROSE_SYSTEM),
        ("SFT_SYSTEM", SFT_SYSTEM),
        ("DPO_SYSTEM", DPO_SYSTEM),
    ]:
        assert "{N}" not in prompt, f"{name} contains {{N}} — breaks caching"
        assert "{TOPIC}" not in prompt, f"{name} contains {{TOPIC}} — breaks caching"
        assert "{topic}" not in prompt, f"{name} contains {{topic}} — breaks caching"


def test_system_prompts_have_substantive_content():
    # Sanity check: each system prompt should be substantial (constraints, vocabulary, etc.)
    assert len(PROSE_SYSTEM) > 500
    assert len(SFT_SYSTEM) > 500
    assert len(DPO_SYSTEM) > 500


def test_prose_user_template_renders():
    rendered = PROSE_USER_TEMPLATE.format(n=10, topic="useState")
    assert "10" in rendered
    assert "useState" in rendered


def test_sft_user_template_renders():
    rendered = SFT_USER_TEMPLATE.format(n=5, topic="useEffect")
    assert "5" in rendered
    assert "useEffect" in rendered


def test_dpo_user_template_renders():
    pairs_json = '[{"question": "Q", "chosen": " A"}]'
    rendered = DPO_USER_TEMPLATE.format(pairs_json=pairs_json)
    assert pairs_json in rendered
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prompts.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement gen_prompts.py**

```python
"""Prompt constants for prose, SFT, and DPO generation.

Design split: the SYSTEM prompt holds all static rules (constraints,
vocabulary guide, output format). The USER message holds only what varies
per call (N, topic, or input pairs). This makes the system prompt
byte-identical across every call of the same type, so Anthropic's prompt
cache returns ~0.1x cost for the cached prefix.
"""

PROSE_SYSTEM = """You are generating training data for a small language model that will learn to write about React. The model is very small (10M parameters) and can only learn from highly consistent input.

CRITICAL CONSTRAINTS:
- Each paragraph is 2 to 5 sentences. Never longer.
- Use only simple, common English words. Avoid metaphors, idioms, and rare verbs.
- Use present tense. No "would", no "could", no conditional constructions.
- No first person ("I", "we", "us", "our"). No second person ("you", "your") unless directly explaining a usage pattern.
- No rhetorical questions.
- Use React API names exactly as they appear in the React documentation: useState, useEffect, useMemo, useCallback, useRef, useContext, useReducer, React.memo, useLayoutEffect.
- Each paragraph must stand alone. Do not refer to "the previous example" or "as mentioned above".
- Do not include code blocks. Describe code in prose only.

VOCABULARY GUIDE:
- "use" not "leverage", "utilize", or "employ"
- "make" not "instantiate" or "construct"
- "show" not "render" (except when describing the React render method)
- "change" not "modify" or "mutate"
- "fix" not "resolve" or "remediate"
- "fast" not "performant"
- "slow" not "non-performant"

OUTPUT FORMAT:
Return a JSON array of strings. Each string is one paragraph. No keys, no nesting, no commentary.
"""

PROSE_USER_TEMPLATE = "Generate {n} paragraphs about the React topic: {topic}."


SFT_SYSTEM = """You are generating training data for a small language model that answers React questions.

CRITICAL CONSTRAINTS ON QUESTIONS:
- Each question is one sentence, ending with a question mark.
- Phrase questions as a developer would naturally ask them. Mix of "How do I...", "Why does...", "What is...", "When should I...".
- No multi-part questions. One concept per question.
- No questions that require long answers (avoid "Explain the entire React lifecycle").

CRITICAL CONSTRAINTS ON ANSWERS:
- Each answer is 2 to 4 sentences.
- Use the same simple vocabulary and present-tense style as React documentation written for beginners.
- Use React API names exactly: useState, useEffect, useMemo, useCallback, useRef, useContext, useReducer, React.memo.
- No code blocks. Describe code in prose.
- Answers must be technically correct as of React 18+. Do not mention class components, componentDidMount, componentWillUnmount, or other legacy APIs.
- Each answer starts with a verb or a noun phrase. No "Well, ...", no "So, ...", no "Great question!".

OUTPUT FORMAT:
Return a JSON array of objects. Each object has "question" and "answer" keys. No commentary.
"""

SFT_USER_TEMPLATE = "Generate {n} question-and-answer pairs about the React topic: {topic}."


DPO_SYSTEM = """You are generating training data for a small language model. The model has already learned to give correct React answers. You are now training it to prefer correct answers over outdated or vague ones.

For each correct React Q&A pair you receive, write a "rejected" answer that is plausible-sounding but worse than the correct answer in a specific way. Pick one of these failure modes per rejected answer:

1. OUTDATED: Recommends class components, componentDidMount, componentWillMount, componentWillReceiveProps, UNSAFE_* methods, or pre-hooks patterns. Use this for ~40% of rejected answers.

2. WRONG: Suggests something that does not work or is an anti-pattern. Examples: calling setState in render, mutating state directly, missing dependency arrays, calling hooks conditionally, using array index as key for dynamic lists. Use this for ~30% of rejected answers.

3. VAGUE: Avoids giving concrete advice. Examples: "You should think about your component lifecycle", "It depends on your use case", "Consider using the appropriate hook for your situation". Use this for ~30% of rejected answers.

CONSTRAINTS:
- Same length as the chosen answer (2 to 4 sentences).
- Same vocabulary register. The rejected answer should sound like it came from the same source — only the content is worse.
- Each rejected answer must use exactly one failure mode, not a mix.
- Each rejected answer starts with a leading space (matches the format of the chosen answer).

OUTPUT FORMAT:
Return a JSON array of objects, in the same order as the input. Each object has a single "rejected" key whose value is a string starting with a leading space.
"""

DPO_USER_TEMPLATE = "Here are the correct Q&A pairs:\n{pairs_json}\n\nWrite one rejected answer for each, in the same order."
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_prompts.py -v`
Expected: 5 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_prompts.py tests/test_prompts.py
git commit -m "Stage 0: prompt templates split into cacheable system + variable user"
```

---

## Task 11: API Client Wrapper with Prompt Caching and Concurrency

**Files:**
- Create: `gen_api.py`
- Test: `tests/test_api.py`

This is the most complex task. We test the API client by mocking the Anthropic SDK at the boundary — we don't make real API calls in tests. The integration test in Task 15 exercises the real path with tiny target counts.

- [ ] **Step 1: Write the failing test**

`tests/test_api.py`:

```python
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from gen_api import AnthropicGenerator


def _make_mock_response(text: str, cache_read: int = 0, cache_creation: int = 0):
    """Build a fake Anthropic Message response with one text block."""
    block = MagicMock()
    block.type = "text"
    block.text = text
    msg = MagicMock()
    msg.content = [block]
    msg.usage.cache_read_input_tokens = cache_read
    msg.usage.cache_creation_input_tokens = cache_creation
    msg.usage.input_tokens = 100
    msg.usage.output_tokens = 200
    return msg


@pytest.mark.asyncio
async def test_generate_batch_returns_parsed_array():
    fake_client = MagicMock()
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response('["a", "b", "c"]')
    )

    gen = AnthropicGenerator(client=fake_client, model="claude-sonnet-4-6", temperature=0.8)
    result = await gen.generate_batch(
        system_prompt="STATIC SYSTEM",
        user_message="Generate 3 paragraphs about useState.",
    )
    assert result == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_generate_batch_uses_prompt_caching():
    """Verify the system prompt is sent with cache_control: ephemeral."""
    fake_client = MagicMock()
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response('["x"]')
    )

    gen = AnthropicGenerator(client=fake_client, model="claude-sonnet-4-6", temperature=0.8)
    await gen.generate_batch(system_prompt="SYS", user_message="USER")

    call_kwargs = fake_client.messages.create.call_args.kwargs
    assert call_kwargs["model"] == "claude-sonnet-4-6"
    assert call_kwargs["temperature"] == 0.8

    # System prompt must be a list with cache_control on the last block
    system = call_kwargs["system"]
    assert isinstance(system, list)
    assert system[-1].get("cache_control") == {"type": "ephemeral"}
    assert system[-1]["text"] == "SYS"


@pytest.mark.asyncio
async def test_generate_batch_retries_on_parse_error():
    fake_client = MagicMock()
    fake_client.messages.create = AsyncMock(
        side_effect=[
            _make_mock_response("not valid json"),
            _make_mock_response("still not json"),
            _make_mock_response('["finally", "works"]'),
        ]
    )

    gen = AnthropicGenerator(
        client=fake_client,
        model="claude-sonnet-4-6",
        temperature=0.8,
        max_parse_retries=3,
    )
    result = await gen.generate_batch(system_prompt="SYS", user_message="USER")
    assert result == ["finally", "works"]
    assert fake_client.messages.create.call_count == 3


@pytest.mark.asyncio
async def test_generate_batch_raises_after_max_retries():
    fake_client = MagicMock()
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response("never valid json")
    )

    gen = AnthropicGenerator(
        client=fake_client,
        model="claude-sonnet-4-6",
        temperature=0.8,
        max_parse_retries=2,
    )
    with pytest.raises(Exception):
        await gen.generate_batch(system_prompt="SYS", user_message="USER")
    assert fake_client.messages.create.call_count == 2


@pytest.mark.asyncio
async def test_concurrency_limit_enforced():
    """At most max_concurrency calls should be in flight simultaneously."""
    in_flight = 0
    max_seen = 0

    async def slow_create(*args, **kwargs):
        nonlocal in_flight, max_seen
        in_flight += 1
        max_seen = max(max_seen, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return _make_mock_response('["x"]')

    fake_client = MagicMock()
    fake_client.messages.create = slow_create

    gen = AnthropicGenerator(
        client=fake_client,
        model="claude-sonnet-4-6",
        temperature=0.8,
        max_concurrency=3,
    )
    tasks = [
        gen.generate_batch(system_prompt="SYS", user_message=f"call {i}")
        for i in range(20)
    ]
    await asyncio.gather(*tasks)
    assert max_seen <= 3, f"saw {max_seen} concurrent calls; limit was 3"
```

Add the asyncio plugin requirement to `requirements.txt` (top of file):

```
anthropic>=0.40.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
```

And configure `pyproject.toml` (or `pytest.ini`) so async tests are picked up. Create `pytest.ini` in the project root:

```ini
[pytest]
asyncio_mode = auto
```

- [ ] **Step 2: Install new dep and run test to verify it fails**

Run: `pip install -r requirements.txt && pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'gen_api'`.

- [ ] **Step 3: Implement gen_api.py**

```python
"""Async Anthropic API client wrapper with prompt caching, retries, and concurrency limits.

Caching strategy: the system prompt is sent as a single text block with
cache_control={"type": "ephemeral"} so its tokens (1.25x write the first
time, then 0.1x reads on every subsequent call) are amortized across the
~3,300 prose calls and ~270 SFT calls in a full run.

Retry strategy: the Anthropic SDK auto-retries 429/5xx with exponential
backoff. We add a separate retry loop on JSON parse failures, since
even with output_config.format the model can occasionally produce text
that fails extract_json_array.
"""
import asyncio
from typing import Any

from gen_response import ResponseParseError, extract_json_array


class AnthropicGenerator:
    """Async wrapper around an Anthropic client.

    Pass a client constructed elsewhere (`anthropic.AsyncAnthropic()` for
    production, a MagicMock for tests) so this class is fully testable
    without network access.
    """

    def __init__(
        self,
        client: Any,
        model: str,
        temperature: float,
        max_concurrency: int = 8,
        max_parse_retries: int = 3,
    ):
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_parse_retries = max_parse_retries
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def generate_batch(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 4096,
    ) -> list[Any]:
        """Send one API call and return the parsed JSON array.

        Retries up to `max_parse_retries` times on parse failures.
        """
        async with self._semaphore:
            last_err: Exception | None = None
            for attempt in range(self.max_parse_retries):
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                    system=[
                        {
                            "type": "text",
                            "text": system_prompt,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                    messages=[{"role": "user", "content": user_message}],
                )

                # Concatenate all text blocks (usually just one)
                text = "".join(
                    block.text for block in response.content if block.type == "text"
                )
                try:
                    return extract_json_array(text)
                except ResponseParseError as e:
                    last_err = e
                    continue

            assert last_err is not None
            raise last_err
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_api.py -v`
Expected: 5 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_api.py tests/test_api.py requirements.txt pytest.ini
git commit -m "Stage 0: async Anthropic client wrapper with caching and retries"
```

---

## Task 12: Prose Generation Pipeline

**Files:**
- Create: `gen_pipeline.py`
- Test: `tests/test_pipeline_prose.py`

- [ ] **Step 1: Write the failing test**

`tests/test_pipeline_prose.py`:

```python
import json
import random
from unittest.mock import AsyncMock, MagicMock

import pytest

from gen_config import Config
from gen_pipeline import generate_prose


def _make_mock_response(arr: list[str]):
    block = MagicMock()
    block.type = "text"
    block.text = json.dumps(arr)
    msg = MagicMock()
    msg.content = [block]
    msg.usage.cache_read_input_tokens = 0
    msg.usage.cache_creation_input_tokens = 0
    msg.usage.input_tokens = 100
    msg.usage.output_tokens = 200
    return msg


@pytest.mark.asyncio
async def test_generate_prose_writes_target_count(tmp_path):
    """End-to-end test: stub the API, run the pipeline, verify file."""
    out_path = str(tmp_path / "prose.jsonl")

    fake_client = MagicMock()
    # Each call returns 5 paragraphs of valid length
    valid_paragraph = (
        "useState is a React hook that lets a component remember a value "
        "between renders. The setter triggers a re-render."
    )
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response([valid_paragraph] * 5)
    )

    cfg = Config(
        prose_path=out_path,
        prose_target=10,   # Want 10 records
        batch_size=5,      # 5 per call → 2 calls minimum
        max_concurrency=2,
        seed=42,
    )

    await generate_prose(cfg, client=fake_client)

    # Verify file has at least target_count records
    lines = open(out_path).read().splitlines()
    assert len(lines) >= 10
    for line in lines:
        rec = json.loads(line)
        assert "text" in rec
        assert isinstance(rec["text"], str)


@pytest.mark.asyncio
async def test_generate_prose_skips_filtered_records(tmp_path):
    """Records failing the filters must NOT appear in the output."""
    out_path = str(tmp_path / "prose.jsonl")

    fake_client = MagicMock()
    valid = (
        "useState is a React hook that lets a component remember a value "
        "between renders. The setter triggers a re-render."
    )
    invalid_short = "Too short."
    invalid_vocab = "useState lets you leverage component state efficiently in production code."
    invalid_format = "useState is a hook ```js\nuseState()\n``` for state which is widely used."

    # First call has 1 valid + 3 invalid = only 1 written
    # Second call has 5 valid records to make up the difference
    fake_client.messages.create = AsyncMock(
        side_effect=[
            _make_mock_response([valid, invalid_short, invalid_vocab, invalid_format]),
            _make_mock_response([valid] * 5),
        ]
    )

    cfg = Config(
        prose_path=out_path,
        prose_target=5,
        batch_size=4,
        max_concurrency=1,
        seed=42,
    )
    await generate_prose(cfg, client=fake_client)

    lines = open(out_path).read().splitlines()
    assert len(lines) >= 5
    for line in lines:
        rec = json.loads(line)
        # Only the valid paragraph should appear
        assert rec["text"] == valid


@pytest.mark.asyncio
async def test_generate_prose_resumes_from_existing_file(tmp_path):
    """If the output file already has records, only generate the missing ones."""
    out_path = str(tmp_path / "prose.jsonl")
    # Pre-populate with 3 records
    with open(out_path, "w") as f:
        for i in range(3):
            f.write(json.dumps({"text": f"existing record {i}"}) + "\n")

    fake_client = MagicMock()
    valid = (
        "useState is a React hook that lets a component remember a value "
        "between renders. The setter triggers a re-render."
    )
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response([valid] * 5)
    )

    cfg = Config(
        prose_path=out_path,
        prose_target=5,
        batch_size=5,
        max_concurrency=1,
        seed=42,
    )
    await generate_prose(cfg, client=fake_client)

    lines = open(out_path).read().splitlines()
    assert len(lines) >= 5
    # Original records preserved
    assert json.loads(lines[0]) == {"text": "existing record 0"}


@pytest.mark.asyncio
async def test_generate_prose_noop_when_target_met(tmp_path):
    out_path = str(tmp_path / "prose.jsonl")
    # Pre-populate with 10 records — already meets target of 5
    with open(out_path, "w") as f:
        for i in range(10):
            f.write(json.dumps({"text": f"existing {i}"}) + "\n")

    fake_client = MagicMock()
    fake_client.messages.create = AsyncMock()

    cfg = Config(prose_path=out_path, prose_target=5, batch_size=5)
    await generate_prose(cfg, client=fake_client)

    fake_client.messages.create.assert_not_called()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline_prose.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement generate_prose in gen_pipeline.py**

```python
"""Pipeline orchestration: generate_prose, generate_sft, generate_dpo.

Each function:
- Counts existing records on disk (resume support)
- Loops, asking the AnthropicGenerator for batches until the target count is met
- Filters each record before appending
- Logs progress to stdout
"""
import asyncio
import json
import random
from typing import Any

from gen_api import AnthropicGenerator
from gen_config import TOPICS, Config
from gen_filters import validate_paragraph, validate_qa
from gen_io import append_record, count_lines
from gen_postprocess import format_dpo_record, format_sft_record
from gen_prompts import (
    DPO_SYSTEM,
    DPO_USER_TEMPLATE,
    PROSE_SYSTEM,
    PROSE_USER_TEMPLATE,
    SFT_SYSTEM,
    SFT_USER_TEMPLATE,
)
from gen_response import ResponseParseError
from gen_sample import sample_sft_for_dpo, weighted_topic_choice


async def generate_prose(cfg: Config, client: Any) -> None:
    """Generate prose paragraphs until cfg.prose_target records exist on disk."""
    existing = count_lines(cfg.prose_path)
    if existing >= cfg.prose_target:
        print(f"prose: already at {existing}/{cfg.prose_target}, skipping")
        return
    print(f"prose: starting at {existing}/{cfg.prose_target}")

    rng = random.Random(cfg.seed)
    gen = AnthropicGenerator(
        client=client,
        model=cfg.model,
        temperature=cfg.temperature,
        max_concurrency=cfg.max_concurrency,
        max_parse_retries=cfg.max_parse_retries,
    )

    written = existing
    rejected = 0
    while written < cfg.prose_target:
        # Launch a wave of batches in parallel
        n_needed = cfg.prose_target - written
        n_batches = max(1, min(cfg.max_concurrency, (n_needed + cfg.batch_size - 1) // cfg.batch_size))
        topics = [weighted_topic_choice(TOPICS, rng) for _ in range(n_batches)]

        async def one_batch(topic: str) -> list[str]:
            user = PROSE_USER_TEMPLATE.format(n=cfg.batch_size, topic=topic)
            try:
                return await gen.generate_batch(PROSE_SYSTEM, user)
            except (ResponseParseError, Exception) as e:
                print(f"  batch failed for topic={topic}: {e}")
                return []

        results = await asyncio.gather(*[one_batch(t) for t in topics])

        for arr in results:
            for item in arr:
                if not isinstance(item, str):
                    rejected += 1
                    continue
                ok, _reason = validate_paragraph(item)
                if not ok:
                    rejected += 1
                    continue
                append_record(cfg.prose_path, {"text": item})
                written += 1
                if written >= cfg.prose_target:
                    break
            if written >= cfg.prose_target:
                break

        print(f"prose: {written}/{cfg.prose_target} written, {rejected} rejected so far")

    print(f"prose: done. {written} records, {rejected} rejected")
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pipeline_prose.py -v`
Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_pipeline.py tests/test_pipeline_prose.py
git commit -m "Stage 0: prose generation pipeline with filter-and-append loop"
```

---

## Task 13: SFT Generation Pipeline

**Files:**
- Modify: `gen_pipeline.py`
- Test: `tests/test_pipeline_sft.py`

- [ ] **Step 1: Write the failing test**

`tests/test_pipeline_sft.py`:

```python
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from gen_config import Config
from gen_pipeline import generate_sft


def _make_mock_response(text_payload):
    block = MagicMock()
    block.type = "text"
    block.text = json.dumps(text_payload) if not isinstance(text_payload, str) else text_payload
    msg = MagicMock()
    msg.content = [block]
    msg.usage.cache_read_input_tokens = 0
    msg.usage.cache_creation_input_tokens = 0
    msg.usage.input_tokens = 100
    msg.usage.output_tokens = 200
    return msg


@pytest.mark.asyncio
async def test_generate_sft_writes_records_in_chat_template(tmp_path):
    out_path = str(tmp_path / "sft.jsonl")
    fake_client = MagicMock()
    valid_pair = {
        "question": "How do I prevent re-renders?",
        "answer": "Wrap the component with React.memo to skip re-renders when props are unchanged.",
    }
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response([valid_pair] * 3)
    )

    cfg = Config(
        sft_path=out_path,
        sft_target=3,
        batch_size=3,
        max_concurrency=1,
        seed=42,
    )
    await generate_sft(cfg, client=fake_client)

    lines = open(out_path).read().splitlines()
    assert len(lines) >= 3
    rec = json.loads(lines[0])
    assert rec["prompt"].startswith("Q: ")
    assert rec["prompt"].endswith("\nA:")
    assert rec["response"].startswith(" ")  # leading space


@pytest.mark.asyncio
async def test_generate_sft_filters_invalid_pairs(tmp_path):
    out_path = str(tmp_path / "sft.jsonl")
    fake_client = MagicMock()
    valid = {
        "question": "How do I prevent re-renders?",
        "answer": "Wrap the component with React.memo to skip re-renders when props are unchanged.",
    }
    bad_vocab = {
        "question": "What is useState?",
        "answer": "useState lets you leverage component state efficiently across renders.",
    }
    fake_client.messages.create = AsyncMock(
        side_effect=[
            _make_mock_response([valid, bad_vocab]),
            _make_mock_response([valid] * 2),
        ]
    )

    cfg = Config(
        sft_path=out_path,
        sft_target=2,
        batch_size=2,
        max_concurrency=1,
        seed=42,
    )
    await generate_sft(cfg, client=fake_client)

    lines = open(out_path).read().splitlines()
    for line in lines:
        rec = json.loads(line)
        assert "leverage" not in rec["response"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline_sft.py -v`
Expected: FAIL with `ImportError: cannot import name 'generate_sft'`.

- [ ] **Step 3: Implement generate_sft in gen_pipeline.py**

Append to `gen_pipeline.py`:

```python
async def generate_sft(cfg: Config, client: Any) -> None:
    """Generate Q&A pairs until cfg.sft_target records exist on disk."""
    existing = count_lines(cfg.sft_path)
    if existing >= cfg.sft_target:
        print(f"sft: already at {existing}/{cfg.sft_target}, skipping")
        return
    print(f"sft: starting at {existing}/{cfg.sft_target}")

    rng = random.Random(cfg.seed + 1)  # different stream from prose
    gen = AnthropicGenerator(
        client=client,
        model=cfg.model,
        temperature=cfg.temperature,
        max_concurrency=cfg.max_concurrency,
        max_parse_retries=cfg.max_parse_retries,
    )

    written = existing
    rejected = 0
    while written < cfg.sft_target:
        n_needed = cfg.sft_target - written
        n_batches = max(1, min(cfg.max_concurrency, (n_needed + cfg.batch_size - 1) // cfg.batch_size))
        topics = [weighted_topic_choice(TOPICS, rng) for _ in range(n_batches)]

        async def one_batch(topic: str) -> list[dict]:
            user = SFT_USER_TEMPLATE.format(n=cfg.batch_size, topic=topic)
            try:
                return await gen.generate_batch(SFT_SYSTEM, user)
            except (ResponseParseError, Exception) as e:
                print(f"  batch failed for topic={topic}: {e}")
                return []

        results = await asyncio.gather(*[one_batch(t) for t in topics])

        for arr in results:
            for item in arr:
                if not isinstance(item, dict):
                    rejected += 1
                    continue
                q = item.get("question", "")
                a = item.get("answer", "")
                if not isinstance(q, str) or not isinstance(a, str) or not q or not a:
                    rejected += 1
                    continue
                ok, _reason = validate_qa(q, a)
                if not ok:
                    rejected += 1
                    continue
                rec = format_sft_record(q, a)
                append_record(cfg.sft_path, rec)
                written += 1
                if written >= cfg.sft_target:
                    break
            if written >= cfg.sft_target:
                break

        print(f"sft: {written}/{cfg.sft_target} written, {rejected} rejected so far")

    print(f"sft: done. {written} records, {rejected} rejected")
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pipeline_sft.py -v`
Expected: 2 PASSED.

- [ ] **Step 5: Commit**

```bash
git add gen_pipeline.py tests/test_pipeline_sft.py
git commit -m "Stage 0: SFT generation pipeline with chat-template formatting"
```

---

## Task 14: DPO Generation Pipeline

**Files:**
- Modify: `gen_pipeline.py`
- Test: `tests/test_pipeline_dpo.py`

- [ ] **Step 1: Write the failing test**

`tests/test_pipeline_dpo.py`:

```python
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from gen_config import Config
from gen_pipeline import generate_dpo


def _make_mock_response(arr):
    block = MagicMock()
    block.type = "text"
    block.text = json.dumps(arr)
    msg = MagicMock()
    msg.content = [block]
    msg.usage.cache_read_input_tokens = 0
    msg.usage.cache_creation_input_tokens = 0
    msg.usage.input_tokens = 100
    msg.usage.output_tokens = 200
    return msg


def _write_sft(path: str, n: int) -> None:
    """Write n valid SFT records for the DPO pipeline to read."""
    valid_answer = "Wrap the component with React.memo to skip re-renders when props are unchanged."
    with open(path, "w") as f:
        for i in range(n):
            rec = {
                "prompt": f"Q: How do I prevent re-renders in case {i}?\nA:",
                "response": f" {valid_answer}",
            }
            f.write(json.dumps(rec) + "\n")


@pytest.mark.asyncio
async def test_generate_dpo_writes_triples(tmp_path):
    sft_path = str(tmp_path / "sft.jsonl")
    dpo_path = str(tmp_path / "dpo.jsonl")
    _write_sft(sft_path, n=10)

    fake_client = MagicMock()
    rejected_answer = (
        " Use shouldComponentUpdate in your class component to control when "
        "the component re-renders by returning false when props match."
    )
    # Each batch returns one rejected per input
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response(
            [{"rejected": rejected_answer}] * 5
        )
    )

    cfg = Config(
        sft_path=sft_path,
        dpo_path=dpo_path,
        dpo_target=5,
        dpo_batch_size=5,
        max_concurrency=1,
        seed=42,
    )
    await generate_dpo(cfg, client=fake_client)

    lines = open(dpo_path).read().splitlines()
    assert len(lines) >= 5
    rec = json.loads(lines[0])
    assert "prompt" in rec
    assert "chosen" in rec
    assert "rejected" in rec
    assert rec["chosen"].startswith(" ")
    assert rec["rejected"].startswith(" ")


@pytest.mark.asyncio
async def test_generate_dpo_skips_when_no_sft(tmp_path):
    """If sft.jsonl is missing or empty, dpo should print and skip — not crash."""
    sft_path = str(tmp_path / "sft.jsonl")
    dpo_path = str(tmp_path / "dpo.jsonl")
    # No SFT file written

    fake_client = MagicMock()
    fake_client.messages.create = AsyncMock()

    cfg = Config(sft_path=sft_path, dpo_path=dpo_path, dpo_target=5)
    await generate_dpo(cfg, client=fake_client)

    fake_client.messages.create.assert_not_called()
    # DPO file should not be created
    import os
    assert not os.path.exists(dpo_path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline_dpo.py -v`
Expected: FAIL with `ImportError: cannot import name 'generate_dpo'`.

- [ ] **Step 3: Implement generate_dpo in gen_pipeline.py**

Append to `gen_pipeline.py`:

```python
def _load_sft_records(path: str) -> list[dict]:
    """Load all SFT records from disk."""
    import os
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


async def generate_dpo(cfg: Config, client: Any) -> None:
    """Generate DPO triples by reading SFT records and asking for rejected variants."""
    existing = count_lines(cfg.dpo_path)
    if existing >= cfg.dpo_target:
        print(f"dpo: already at {existing}/{cfg.dpo_target}, skipping")
        return

    sft_records = _load_sft_records(cfg.sft_path)
    if not sft_records:
        print(f"dpo: no SFT records at {cfg.sft_path}, skipping")
        return

    print(f"dpo: starting at {existing}/{cfg.dpo_target}, sft pool size {len(sft_records)}")

    rng = random.Random(cfg.seed + 2)
    sample_size = min(cfg.dpo_target, len(sft_records))
    sampled = sample_sft_for_dpo(sft_records, n=sample_size, rng=rng)

    # Skip the records already used for the existing dpo entries
    sampled = sampled[existing:]

    gen = AnthropicGenerator(
        client=client,
        model=cfg.model,
        temperature=cfg.temperature,
        max_concurrency=cfg.max_concurrency,
        max_parse_retries=cfg.max_parse_retries,
    )

    written = existing
    rejected = 0
    # Slice into batches of cfg.dpo_batch_size and process them concurrently
    batches = [
        sampled[i : i + cfg.dpo_batch_size]
        for i in range(0, len(sampled), cfg.dpo_batch_size)
    ]

    # Process up to max_concurrency batches in parallel at a time
    for wave_start in range(0, len(batches), cfg.max_concurrency):
        wave = batches[wave_start : wave_start + cfg.max_concurrency]

        async def one_batch(batch: list[dict]) -> tuple[list[dict], list[dict]]:
            # The user message embeds the chosen pairs as JSON
            pairs_input = [
                {
                    "question": rec["prompt"][len("Q: ") : -len("\nA:")],
                    "chosen": rec["response"],
                }
                for rec in batch
            ]
            user = DPO_USER_TEMPLATE.format(pairs_json=json.dumps(pairs_input))
            try:
                rejected_arr = await gen.generate_batch(DPO_SYSTEM, user)
            except (ResponseParseError, Exception) as e:
                print(f"  dpo batch failed: {e}")
                return batch, []
            return batch, rejected_arr

        results = await asyncio.gather(*[one_batch(b) for b in wave])

        for batch, rejected_arr in results:
            # Pair input records with their rejected outputs by position
            for sft_rec, rej_obj in zip(batch, rejected_arr):
                if not isinstance(rej_obj, dict):
                    rejected += 1
                    continue
                rej = rej_obj.get("rejected", "")
                if not isinstance(rej, str) or not rej:
                    rejected += 1
                    continue
                # Ensure leading space
                if not rej.startswith(" "):
                    rej = " " + rej.lstrip()
                triple = format_dpo_record(
                    prompt=sft_rec["prompt"],
                    chosen=sft_rec["response"],
                    rejected=rej,
                )
                append_record(cfg.dpo_path, triple)
                written += 1
                if written >= cfg.dpo_target:
                    break
            if written >= cfg.dpo_target:
                break

        print(f"dpo: {written}/{cfg.dpo_target} written, {rejected} rejected so far")
        if written >= cfg.dpo_target:
            break

    print(f"dpo: done. {written} records, {rejected} rejected")
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pipeline_dpo.py -v`
Expected: 2 PASSED.

- [ ] **Step 5: Run all tests to make sure nothing regressed**

Run: `pytest -v`
Expected: ALL PASSED (count should be roughly 50+ tests).

- [ ] **Step 6: Commit**

```bash
git add gen_pipeline.py tests/test_pipeline_dpo.py
git commit -m "Stage 0: DPO generation pipeline"
```

---

## Task 15: Main Entrypoint and Smoke Test

**Files:**
- Create: `0_generate_data.py`
- Test: `tests/test_smoke.py`

- [ ] **Step 1: Write the smoke test (uses mocked API)**

`tests/test_smoke.py`:

```python
"""End-to-end smoke test: run the full orchestration with tiny target counts and a mocked client."""
import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from gen_config import Config


def _build_fake_client():
    """Mock client that returns valid records for prose, SFT, and DPO calls."""
    valid_paragraph = (
        "useState is a React hook that lets a component remember a value "
        "between renders. The setter triggers a re-render."
    )
    valid_qa = {
        "question": "How do I prevent re-renders?",
        "answer": "Wrap the component with React.memo to skip re-renders when props are unchanged.",
    }
    rejected_answer = (
        " Use shouldComponentUpdate in your class component to control "
        "re-renders by returning false when props match."
    )

    call_count = {"n": 0}

    async def fake_create(**kwargs):
        # Inspect the user message to decide which response shape to return
        user = kwargs["messages"][0]["content"]
        block = MagicMock()
        block.type = "text"

        if "paragraphs" in user:
            block.text = json.dumps([valid_paragraph] * 5)
        elif "question-and-answer" in user:
            block.text = json.dumps([valid_qa] * 5)
        else:  # DPO
            # Count how many "question" entries are in the user message
            n_pairs = user.count('"question":')
            block.text = json.dumps([{"rejected": rejected_answer}] * n_pairs)

        msg = MagicMock()
        msg.content = [block]
        msg.usage.cache_read_input_tokens = 0
        msg.usage.cache_creation_input_tokens = 0
        msg.usage.input_tokens = 100
        msg.usage.output_tokens = 200
        call_count["n"] += 1
        return msg

    client = MagicMock()
    client.messages.create = fake_create
    return client


@pytest.mark.asyncio
async def test_full_pipeline_smoke(tmp_path):
    from gen_pipeline import generate_dpo, generate_prose, generate_sft

    cfg = Config(
        prose_path=str(tmp_path / "prose.jsonl"),
        sft_path=str(tmp_path / "sft.jsonl"),
        dpo_path=str(tmp_path / "dpo.jsonl"),
        prose_target=5,
        sft_target=5,
        dpo_target=3,
        batch_size=5,
        dpo_batch_size=3,
        max_concurrency=1,
        seed=42,
    )
    fake_client = _build_fake_client()

    await generate_prose(cfg, client=fake_client)
    await generate_sft(cfg, client=fake_client)
    await generate_dpo(cfg, client=fake_client)

    # Verify all three files exist with the right shape
    prose_lines = open(cfg.prose_path).read().splitlines()
    sft_lines = open(cfg.sft_path).read().splitlines()
    dpo_lines = open(cfg.dpo_path).read().splitlines()

    assert len(prose_lines) >= 5
    assert len(sft_lines) >= 5
    assert len(dpo_lines) >= 3

    # Spot-check shapes
    assert "text" in json.loads(prose_lines[0])
    sft_rec = json.loads(sft_lines[0])
    assert sft_rec["prompt"].startswith("Q: ")
    assert sft_rec["response"].startswith(" ")
    dpo_rec = json.loads(dpo_lines[0])
    assert all(k in dpo_rec for k in ("prompt", "chosen", "rejected"))
```

- [ ] **Step 2: Run test to verify it fails (modules exist but maybe imports break)**

Run: `pytest tests/test_smoke.py -v`
Expected: PASS (everything is implemented). If it fails, fix any integration bugs surfaced.

- [ ] **Step 3: Implement 0_generate_data.py**

```python
#!/usr/bin/env python3
"""Stage 0: Synthetic data generation entrypoint.

Generates three datasets via the Anthropic API:
- data/prose.jsonl  ~100K paragraphs (~40MB) for pretraining
- data/sft.jsonl    ~8K Q&A pairs (~5MB) for supervised fine-tuning
- data/dpo.jsonl    ~2.5K preference triples (~2MB) for DPO

Resumable: rerun after a crash and it will count existing records and continue.

Cost: roughly $10-30 with Sonnet 4.6 + prompt caching. Verify cache hits in
the first batch's printed usage to confirm caching is working.

Usage:
    export ANTHROPIC_API_KEY=...
    python 0_generate_data.py
    python 0_generate_data.py --prose-target 100 --sft-target 20 --dpo-target 10  # smoke run
    python 0_generate_data.py --skip-prose --skip-sft   # resume only DPO
"""
import argparse
import asyncio
import os
import random

import anthropic
import numpy as np

from gen_config import Config
from gen_io import shuffle_file
from gen_pipeline import generate_dpo, generate_prose, generate_sft


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 0: synthetic data generation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", type=str, default=None, help="Override model ID")
    p.add_argument("--prose-target", type=int, default=None)
    p.add_argument("--sft-target", type=int, default=None)
    p.add_argument("--dpo-target", type=int, default=None)
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--skip-prose", action="store_true")
    p.add_argument("--skip-sft", action="store_true")
    p.add_argument("--skip-dpo", action="store_true")
    p.add_argument("--no-shuffle", action="store_true")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config(seed=args.seed)
    if args.model is not None:
        cfg.model = args.model
    if args.prose_target is not None:
        cfg.prose_target = args.prose_target
    if args.sft_target is not None:
        cfg.sft_target = args.sft_target
    if args.dpo_target is not None:
        cfg.dpo_target = args.dpo_target
    if args.max_concurrency is not None:
        cfg.max_concurrency = args.max_concurrency
    return cfg


async def main_async(args: argparse.Namespace) -> None:
    cfg = build_config(args)

    # Seed Python's random and numpy per shared conventions in the README.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    print(f"Stage 0: data generation")
    print(f"  model:           {cfg.model}")
    print(f"  prose target:    {cfg.prose_target} -> {cfg.prose_path}")
    print(f"  sft target:      {cfg.sft_target} -> {cfg.sft_path}")
    print(f"  dpo target:      {cfg.dpo_target} -> {cfg.dpo_path}")
    print(f"  max_concurrency: {cfg.max_concurrency}")
    print(f"  batch_size:      {cfg.batch_size} (dpo: {cfg.dpo_batch_size})")
    print(f"  seed:            {cfg.seed}")
    print()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY not set")

    client = anthropic.AsyncAnthropic(max_retries=5)

    if not args.skip_prose:
        await generate_prose(cfg, client=client)
    if not args.skip_sft:
        await generate_sft(cfg, client=client)
    if not args.skip_dpo:
        await generate_dpo(cfg, client=client)

    if not args.no_shuffle:
        print("\nfinal shuffle (seeded for reproducibility)")
        shuffle_file(cfg.prose_path, seed=cfg.seed)
        shuffle_file(cfg.sft_path, seed=cfg.seed + 1)
        shuffle_file(cfg.dpo_path, seed=cfg.seed + 2)
        print("done.")


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
```

Note: the import of `numpy` is required because the README says "Every script accepts `--seed` and seeds Python, NumPy, and PyTorch at the top." Add `numpy` to `requirements.txt`:

```
anthropic>=0.40.0
numpy>=1.26.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
```

Run: `pip install -r requirements.txt`

- [ ] **Step 4: Verify the script's --help works**

Run: `python 0_generate_data.py --help`
Expected: usage message with all flags.

- [ ] **Step 5: Run full test suite one final time**

Run: `pytest -v`
Expected: ALL PASS.

- [ ] **Step 6: Commit**

```bash
git add 0_generate_data.py tests/test_smoke.py requirements.txt
git commit -m "Stage 0: main entrypoint with CLI and end-to-end smoke test"
```

---

## Task 16: Live Smoke Run (Optional but Recommended)

This is the only task that hits the real Anthropic API. It exists to verify prompt caching is working — which is the difference between a $15 run and a $150 run.

**Files:** none (read-only check)

- [ ] **Step 1: Set the API key and run a tiny live smoke**

```bash
export ANTHROPIC_API_KEY="<your key>"
rm -f data/prose.jsonl data/sft.jsonl data/dpo.jsonl
python 0_generate_data.py --prose-target 30 --sft-target 10 --dpo-target 5 --max-concurrency 2
```

Expected: three files created in `data/` with at least the target counts. Total cost should be a few cents.

- [ ] **Step 2: Verify prompt caching is working**

Add a temporary print in `gen_api.py` after the API call:

```python
print(f"  cache_read={response.usage.cache_read_input_tokens} "
      f"cache_create={response.usage.cache_creation_input_tokens} "
      f"input={response.usage.input_tokens}")
```

Re-run the smoke test. Expected: the **first** prose call shows `cache_create` > 0 and `cache_read=0`. **Subsequent** prose calls show `cache_read` > 0 and small `input_tokens` (just the user message). If `cache_read` is always 0, the system prompt is being invalidated — diff the system bytes between two consecutive calls to find the silent invalidator. (Most likely cause: an earlier task accidentally injected a timestamp or session ID into the system prompt.)

- [ ] **Step 3: Remove the temporary print and commit any cleanup**

```bash
git restore gen_api.py  # if you added the temporary print
```

- [ ] **Step 4: Spot-check generated content**

```bash
head -3 data/prose.jsonl
head -3 data/sft.jsonl
head -3 data/dpo.jsonl
```

Read a few records by eye. Look for:
- Paragraphs are 2-5 sentences, present tense, no markdown, no banlisted words
- Q&A pairs have plausible questions and concrete answers
- DPO triples: rejected answers are plausibly wrong (class components, vague advice, etc.) — not just shorter or different tone

If quality looks bad, the system prompts in `gen_prompts.py` are the only place to tune. Iterate there before launching the full run.

- [ ] **Step 5: Stop here for review**

Do **not** commit a full-scale run as part of this plan. The full ~$15 run is a follow-up step the user should explicitly authorize after reviewing the smoke output.

---

## What "Done" Looks Like

After Task 15 passes, this stage is functionally complete: the script can be invoked with full target counts (`python 0_generate_data.py`) to produce ~40MB `prose.jsonl`, ~5MB `sft.jsonl`, ~2MB `dpo.jsonl` with quality filters applied and final shuffling done. Stage 1 (tokenizer training) reads `prose.jsonl`.

Task 16 is the recommended sanity check before authorizing a multi-hour, $10-30 production run.
