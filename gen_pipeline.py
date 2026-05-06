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
