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
# We match whole words case-insensitively; phrases match as substrings.
BANNED_WORDS = {
    "leverage", "utilize", "robust", "comprehensive", "seamlessly",
}
BANNED_PHRASES = {
    "in this article", "as mentioned", "let's", "we'll",
}

def _stem(word: str) -> str:
    """Return a regex stem for a banlisted lemma that catches inflections.

    Trailing silent 'e' is dropped (leverage -> leverag matches leveraging,
    utilize -> utiliz matches utilizing/utilization). Adverbial '-ly' is
    stripped (seamlessly -> seamless catches seamless).
    """
    if word.endswith("ly") and len(word) > 4:
        word = word[:-2]
    if word.endswith("e") and len(word) > 2:
        word = word[:-1]
    return word


_BANNED_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(_stem(w)) for w in BANNED_WORDS) + r")\w*\b",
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
