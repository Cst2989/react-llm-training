import random
from collections import Counter

from gen_config import TOPICS
from gen_sample import sample_sft_for_dpo, weighted_topic_choice


def test_weighted_topic_choice_returns_valid_topic():
    rng = random.Random(0)
    for _ in range(100):
        t = weighted_topic_choice(TOPICS, rng)
        assert t in TOPICS


def test_weighted_topic_choice_distribution_roughly_matches_weights():
    rng = random.Random(42)
    n = 20_000
    counts = Counter(weighted_topic_choice(TOPICS, rng) for _ in range(n))
    # For each topic, the empirical frequency should be within 30% of the weight
    # (loose because we only draw 20K samples).
    for topic, weight in TOPICS.items():
        empirical = counts[topic] / n
        assert abs(empirical - weight) / weight < 0.30, (
            f"{topic}: weight {weight}, empirical {empirical}"
        )


def test_weighted_topic_choice_deterministic_with_seed():
    rng_a = random.Random(7)
    rng_b = random.Random(7)
    a = [weighted_topic_choice(TOPICS, rng_a) for _ in range(50)]
    b = [weighted_topic_choice(TOPICS, rng_b) for _ in range(50)]
    assert a == b


def test_sample_sft_for_dpo_picks_n_records():
    sft = [{"prompt": f"Q: q{i}\nA:", "response": f" a{i}"} for i in range(100)]
    rng = random.Random(0)
    picked = sample_sft_for_dpo(sft, n=10, rng=rng)
    assert len(picked) == 10
    # Subset of input
    for rec in picked:
        assert rec in sft


def test_sample_sft_for_dpo_no_duplicates():
    sft = [{"prompt": f"Q: q{i}\nA:", "response": f" a{i}"} for i in range(100)]
    rng = random.Random(0)
    picked = sample_sft_for_dpo(sft, n=50, rng=rng)
    seen = {rec["prompt"] for rec in picked}
    assert len(seen) == 50


def test_sample_sft_for_dpo_caps_at_population_size():
    sft = [{"prompt": f"Q: q{i}\nA:", "response": f" a{i}"} for i in range(5)]
    rng = random.Random(0)
    picked = sample_sft_for_dpo(sft, n=100, rng=rng)
    assert len(picked) == 5
