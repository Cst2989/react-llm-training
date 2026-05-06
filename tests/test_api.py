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
