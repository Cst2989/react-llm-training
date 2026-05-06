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
