"""Transformer architecture for Stage 2 pretraining.

Pre-norm decoder-only transformer with RMSNorm, RoPE, SwiGLU FFN, and
tied input/output embeddings. Matches the modern small-LLM stack
(Llama 3, Mistral, Qwen). All choices documented in DESIGN_2.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square layer normalization.

    Like LayerNorm but without the per-feature mean subtraction. Each
    feature is divided by the RMS of the input vector, then multiplied by
    a learned per-feature scale. No bias.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMS computed over the last dim
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight
