"""Hyperparameters for Stage 2 pretraining.

Defaults locked per DESIGN_2. The 10M-parameter model dimensions come from
the README's shared model conventions; the optimization defaults follow
the GPT/Llama small-model standard (LR 3e-4, beta2 0.95, weight decay 0.1,
grad clip 1.0, cosine schedule with 1000-step warmup).
"""
from dataclasses import dataclass


@dataclass
class PretrainConfig:
    # Model dimensions (locked across every training stage; from README)
    vocab_size: int = 8192
    context_length: int = 256
    embed_dim: int = 256
    n_layers: int = 8
    n_heads: int = 8        # per-head dim = embed_dim / n_heads = 32
    ffn_dim: int = 1024     # 4x embed_dim, standard transformer ratio
    dropout: float = 0.1    # residual dropout; pretraining only

    # Training
    batch_size: int = 32
    grad_accum_steps: int = 4    # Effective batch = 128
    max_steps: int = 50000
    learning_rate: float = 3e-4   # Karpathy constant
    min_learning_rate: float = 3e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95           # LLM standard; lower than Adam's 0.999

    # Logging / checkpointing
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 10
    save_interval: int = 2000

    # I/O paths
    prose_path: str = "data/prose.jsonl"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    train_tokens_path: str = "data/prose_tokens.pt"
    val_tokens_path: str = "data/val_tokens.pt"
    checkpoint_path: str = "checkpoints/base.pt"
    best_checkpoint_path: str = "checkpoints/base_best.pt"

    # Reproducibility
    seed: int = 42
