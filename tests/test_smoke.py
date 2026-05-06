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
