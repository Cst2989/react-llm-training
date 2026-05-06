import math
from gen_config import Config, TOPICS


def test_topics_sum_to_one():
    total = sum(TOPICS.values())
    assert math.isclose(total, 1.0, abs_tol=1e-6), f"TOPICS sum to {total}, not 1.0"


def test_topics_nonempty_and_positive():
    assert len(TOPICS) > 0
    for name, weight in TOPICS.items():
        assert isinstance(name, str)
        assert weight > 0


def test_config_has_required_fields():
    cfg = Config()
    assert cfg.model.startswith("claude-")
    assert cfg.prose_target > 0
    assert cfg.sft_target > 0
    assert cfg.dpo_target > 0
    assert cfg.batch_size > 0
    assert 0 < cfg.temperature <= 1.0
    assert cfg.max_concurrency > 0
    assert cfg.seed == 42  # Default per shared conventions in README


def test_config_paths_default():
    cfg = Config()
    assert cfg.prose_path.endswith("prose.jsonl")
    assert cfg.sft_path.endswith("sft.jsonl")
    assert cfg.dpo_path.endswith("dpo.jsonl")
