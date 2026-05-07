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


def precompute_rope_cache(
    head_dim: int, max_seq_len: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin tables for RoPE.

    Returns (cos, sin) each of shape (max_seq_len, head_dim/2).

    Each pair of dimensions (2k, 2k+1) shares an inverse-frequency
    `1 / base^(2k/head_dim)`. The angle for position p, pair k is
    p * inv_freq[k]. We precompute cos and sin of these angles once
    and reuse them across the whole training run.
    """
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half).float() / half))
    positions = torch.arange(max_seq_len).float()
    angles = positions[:, None] * inv_freq[None, :]  # (max_seq_len, half)
    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE rotation to a Q or K tensor.

    x:   (batch, n_heads, seq_len, head_dim)
    cos: (seq_len, head_dim/2) — sliced from the precomputed cache
    sin: (seq_len, head_dim/2)

    Splits the last dim into pairs (x_even, x_odd), rotates each pair by
    the per-position angle, then re-interleaves.
    """
    # Split into even and odd halves of the head_dim
    x_even = x[..., 0::2]   # (B, H, T, head_dim/2)
    x_odd = x[..., 1::2]    # (B, H, T, head_dim/2)

    # Broadcast cos/sin to match x's batch and head dims
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    # Rotation: [x_even, x_odd] -> [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos]
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos

    # Re-interleave
    rotated = torch.stack([rotated_even, rotated_odd], dim=-1)
    return rotated.flatten(-2)
