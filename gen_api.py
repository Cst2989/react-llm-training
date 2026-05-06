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
