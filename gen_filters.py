"""Quality filters applied before writing each generated record.

Three filters per design: length, vocabulary banlist, format.
Each returns True if the record passes, False otherwise.
"""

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
