"""Sampling helpers: topic distribution and SFT-to-DPO subset selection."""
import random
from typing import Any


def weighted_topic_choice(topics: dict[str, float], rng: random.Random) -> str:
    """Pick one topic name with probability equal to its weight.

    Topic weights are expected to sum to ~1.0 but random.choices does not
    require this — it normalizes internally. Pass a seeded random.Random for
    reproducibility.
    """
    names = list(topics.keys())
    weights = list(topics.values())
    return rng.choices(names, weights=weights, k=1)[0]


def sample_sft_for_dpo(
    sft_records: list[dict[str, Any]],
    n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Pick up to n records uniformly without replacement from sft_records.

    The DPO stage produces ~2.5K triples from ~8K SFT pairs — we want a
    reproducible random subset, not the first 2.5K.
    """
    n = min(n, len(sft_records))
    return rng.sample(sft_records, n)
