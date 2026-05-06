"""Format raw model output into the JSONL record shapes used by downstream stages.

The SFT chat template is rigid by design: ``Q: <question>\\nA:`` for the prompt,
with the response starting with a leading space. The leading space matters for
BPE tokenization — `` Use`` and ``Use`` are different tokens.
"""


def format_sft_record(question: str, answer: str) -> dict[str, str]:
    """Build an SFT record from a raw question and answer.

    Ensures the response starts with exactly one leading space, regardless of
    whether the model emitted it.
    """
    answer = answer.lstrip()
    return {
        "prompt": f"Q: {question}\nA:",
        "response": f" {answer}",
    }


def format_dpo_record(prompt: str, chosen: str, rejected: str) -> dict[str, str]:
    """Build a DPO triple. Prompt and responses are passed through verbatim."""
    return {
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
    }
