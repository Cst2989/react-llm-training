"""Configuration and topic manifest for Stage 0 data generation.

The Config dataclass holds all hyperparameters. Topic weights are fixed
across runs; they sum to 1.0 so they can be used directly with random.choices.
"""
from dataclasses import dataclass, field


# Topic distribution per DESIGN_0. Weights must sum to 1.0.
TOPICS: dict[str, float] = {
    "useState": 0.10,
    "useEffect": 0.15,           # Highest because it's the most discussed
    "useMemo": 0.05,
    "useCallback": 0.05,
    "useRef": 0.04,
    "useContext": 0.04,
    "useReducer": 0.03,
    "components_props": 0.10,
    "jsx_basics": 0.06,
    "rendering": 0.08,           # When and why components re-render
    "lifting_state": 0.04,
    "controlled_inputs": 0.04,
    "lists_and_keys": 0.04,
    "conditional_rendering": 0.04,
    "memoization": 0.06,
    "common_mistakes": 0.08,
}


@dataclass
class Config:
    # Model and API settings
    model: str = "claude-sonnet-4-6"
    temperature: float = 0.8       # Within design's 0.7-0.9 range
    max_concurrency: int = 8       # Concurrent in-flight API calls

    # Per-batch sizes
    batch_size: int = 30           # Records requested per API call (design: 20-50)
    dpo_batch_size: int = 25       # Slightly smaller; DPO output is larger per item

    # Target dataset sizes
    prose_target: int = 100_000
    sft_target: int = 8_000
    dpo_target: int = 2_500

    # Output paths
    prose_path: str = "data/prose.jsonl"
    sft_path: str = "data/sft.jsonl"
    dpo_path: str = "data/dpo.jsonl"

    # Reproducibility (matches README convention)
    seed: int = 42

    # Retry settings for malformed responses (structured output should make this rare)
    max_parse_retries: int = 3
