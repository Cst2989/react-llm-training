"""Quality filters applied before writing each generated record.

Three filters per design: length, vocabulary banlist, format.
Each returns True if the record passes, False otherwise.
"""

import re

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


# Words and phrases we never want in the corpus (per DESIGN_0).
# We list inflected forms explicitly because the banlist is small and
# explicit beats clever stemming for readability.
BANNED_WORDS = {
    "leverage", "leverages", "leveraged", "leveraging",
    "utilize", "utilizes", "utilized", "utilizing", "utilization",
    "robust", "robustness", "robustly",
    "comprehensive", "comprehensively",
    "seamless", "seamlessly",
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


# Non-ASCII smart quotes that the model may emit.
_BAD_QUOTES = ("“", "”", "‘", "’")  # left/right double quote, left/right single quote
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
