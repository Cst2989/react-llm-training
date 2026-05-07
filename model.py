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


class Attention(nn.Module):
    """Multi-head causal self-attention with RoPE on Q and K.

    Uses F.scaled_dot_product_attention for the dot-product / softmax /
    causal-mask kernel — the optimized PyTorch path. We apply RoPE to Q
    and K before calling SDPA so position info enters the attention score.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        max_seq_len: int,
        dropout: float,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        # Q, K, V projections — no biases (Llama convention)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Precompute RoPE cache; register as buffer so it moves with .to(device)
        cos, sin = precompute_rope_cache(self.head_dim, max_seq_len, rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        assert T <= self.max_seq_len, f"seq_len {T} exceeds max {self.max_seq_len}"

        # Project to Q, K, V and reshape to (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K (not V)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # SDPA with causal mask. Dropout only used during training inside SDPA.
        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # Merge heads back: (B, n_heads, T, head_dim) -> (B, T, embed_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (gated).

    Output: down_proj(silu(gate_proj(x)) * up_proj(x))

    Three linear layers, no biases. Outperforms ReLU and GELU at small
    scale; standard since Llama 1.
    """

    def __init__(self, embed_dim: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: RMSNorm -> Attention -> residual ->
    RMSNorm -> SwiGLU -> residual.

    Residual dropout (after attention output, before residual add) is
    applied during training only.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        ffn_dim: int,
        max_seq_len: int,
        dropout: float,
    ):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.attn = Attention(embed_dim, n_heads, max_seq_len, dropout)
        self.norm2 = RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ffn_dim)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.resid_dropout(self.attn(self.norm1(x)))
        x = x + self.resid_dropout(self.ffn(self.norm2(x)))
        return x


class Transformer(nn.Module):
    """Decoder-only transformer with tied input/output embeddings.

    Input: (batch, seq_len) integer token IDs.
    Output: (batch, seq_len, vocab_size) logits over the vocabulary.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=cfg.embed_dim,
                n_heads=cfg.n_heads,
                ffn_dim=cfg.ffn_dim,
                max_seq_len=cfg.context_length,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        self.final_norm = RMSNorm(cfg.embed_dim)
        # Tied output head: the same parameter as the input embedding.
        self.lm_head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """GPT-2 style init: linear and embedding weights ~ N(0, 0.02),
        RMSNorm scale = 1.0, no biases (verified separately)."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
