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
async def test_generate_dpo_normalizes_multiple_leading_spaces(tmp_path):
    """Rejected with multiple leading spaces must collapse to exactly one."""
    sft_path = str(tmp_path / "sft.jsonl")
    dpo_path = str(tmp_path / "dpo.jsonl")
    _write_sft(sft_path, n=2)

    fake_client = MagicMock()
    # Model returns multi-space rejected (simulating sloppy output)
    multi_space_rejected = "   You should think about your component lifecycle and consider whether re-rendering is necessary."
    fake_client.messages.create = AsyncMock(
        return_value=_make_mock_response(
            [{"rejected": multi_space_rejected}] * 2
        )
    )

    cfg = Config(
        sft_path=sft_path,
        dpo_path=dpo_path,
        dpo_target=2,
        dpo_batch_size=2,
        max_concurrency=1,
        seed=42,
    )
    await generate_dpo(cfg, client=fake_client)

    lines = open(dpo_path).read().splitlines()
    assert len(lines) >= 2
    for line in lines:
        rec = json.loads(line)
        # Exactly one leading space, regardless of how many the model emitted
        assert rec["rejected"].startswith(" ")
        assert not rec["rejected"].startswith("  "), (
            f"rejected has multiple leading spaces: {rec['rejected'][:5]!r}"
        )


@pytest.mark.asyncio
async def test_generate_dpo_handles_length_mismatch(tmp_path):
    """If model returns fewer rejected items than batch size, the missing items
    must be counted (logged) — not silently dropped."""
    sft_path = str(tmp_path / "sft.jsonl")
    dpo_path = str(tmp_path / "dpo.jsonl")
    _write_sft(sft_path, n=4)

    fake_client = MagicMock()
    valid_rejected = " Use shouldComponentUpdate in your class component to control re-renders."
    # Batch of 4 SFT records but only 2 rejected returned
    fake_client.messages.create = AsyncMock(
        side_effect=[
            _make_mock_response([{"rejected": valid_rejected}] * 2),  # too few
            _make_mock_response([{"rejected": valid_rejected}] * 4),  # full
            _make_mock_response([{"rejected": valid_rejected}] * 4),  # full
        ]
    )

    cfg = Config(
        sft_path=sft_path,
        dpo_path=dpo_path,
        dpo_target=4,
        dpo_batch_size=4,
        max_concurrency=1,
        seed=42,
    )
    # Should not crash; the mismatch is logged and counted
    await generate_dpo(cfg, client=fake_client)

    lines = open(dpo_path).read().splitlines()
    # Eventually meets target via subsequent batches
    assert len(lines) >= 4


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
