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
