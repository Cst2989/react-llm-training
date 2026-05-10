"""Configuration for Stage 3 (SFT) — fine-tuning the pretrained base
model on Q&A pairs with masked loss.

Architecture fields mirror PretrainConfig and must match the values used
when base_best.pt was trained, otherwise the state dict will not load.
"""
from dataclasses import dataclass


@dataclass
class SFTConfig:
    # Architecture (must match pretraining)
    vocab_size: int = 8192
    context_length: int = 256
    embed_dim: int = 256
    n_layers: int = 8
    n_heads: int = 8
    ffn_dim: int = 1024
    dropout: float = 0.0  # Off for SFT — we want the model to memorize the format

    # Training
    batch_size: int = 16
    grad_accum_steps: int = 8  # Effective batch 128
    epochs: int = 3
    learning_rate: float = 3e-5  # 10x smaller than pretraining
    min_learning_rate: float = 3e-6
    warmup_steps: int = 100
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    # Logging — sized for a ~168-step run (8K records, batch 16, 8x accum, 3 epochs).
    # eval_interval must be smaller than steps/epoch so it fires multiple times.
    eval_interval: int = 25
    log_interval: int = 10
    save_interval: int = 50

    # Misc
    seed: int = 42

    # I/O paths
    sft_data_path: str = "data/sft.jsonl"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    base_checkpoint_path: str = "checkpoints/base_best.pt"
    checkpoint_path: str = "checkpoints/sft.pt"
    best_checkpoint_path: str = "checkpoints/sft_best.pt"
