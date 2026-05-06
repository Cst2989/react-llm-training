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
