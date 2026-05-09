"""Configuration for Stage 4 (DPO) — direct preference optimization on
the SFT-tuned model.

Architecture fields must match SFT / pretraining, otherwise the state
dict will not load.
"""
from dataclasses import dataclass


@dataclass
class DPOConfig:
    # Architecture (must match SFT/pretraining)
    vocab_size: int = 8192
    context_length: int = 256
    embed_dim: int = 256
    n_layers: int = 8
    n_heads: int = 8
    ffn_dim: int = 1024
    dropout: float = 0.0

    # DPO-specific
    # Note: this is the KL-regularization coefficient in the DPO loss,
    # not AdamW's beta. Higher = policy stays closer to reference.
    dpo_beta: float = 0.1

    # Training
    batch_size: int = 8           # smaller than SFT because each step runs 4 forward passes
    grad_accum_steps: int = 16    # effective batch 128
    epochs: int = 1               # past 1 epoch DPO usually degrades
    learning_rate: float = 5e-6   # ~1/6th of SFT LR; DPO is unstable at higher rates
    min_learning_rate: float = 5e-7
    warmup_steps: int = 50
    weight_decay: float = 0.0     # off — the reference model is the regularizer
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    # Logging — sized for a ~17-step run (2500 records, batch 8, 16x accum, 1 epoch).
    log_interval: int = 2
    eval_interval: int = 5
    save_interval: int = 5

    # Misc
    seed: int = 42

    # I/O paths
    dpo_data_path: str = "data/dpo.jsonl"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    sft_checkpoint_path: str = "checkpoints/sft_best.pt"
    checkpoint_path: str = "checkpoints/dpo.pt"
    best_checkpoint_path: str = "checkpoints/dpo_best.pt"
