import torch
import torch.nn as nn

from model import RMSNorm
from model import precompute_rope_cache, apply_rope


def test_rmsnorm_preserves_shape():
    norm = RMSNorm(dim=64)
    x = torch.randn(2, 10, 64)
    y = norm(x)
    assert y.shape == x.shape


def test_rmsnorm_normalizes_to_unit_rms():
    norm = RMSNorm(dim=64)
    x = torch.randn(4, 64) * 100  # arbitrarily-scaled input
    y = norm(x)
    # After normalization (and with weight=1), each row should have RMS ~= 1
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)


def test_rmsnorm_scale_is_applied():
    """If we set the scale weight to 2.0, output should have RMS ~= 2.0."""
    norm = RMSNorm(dim=64)
    with torch.no_grad():
        norm.weight.fill_(2.0)
    x = torch.randn(4, 64)
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.full_like(rms, 2.0), atol=1e-5)


def test_rmsnorm_weight_initialized_to_ones():
    norm = RMSNorm(dim=64)
    assert torch.all(norm.weight == 1.0)


def test_precompute_rope_cache_shape():
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=256, base=10000.0)
    # head_dim/2 because each pair of dims shares one rotation angle
    assert cos.shape == (256, 16)
    assert sin.shape == (256, 16)


def test_apply_rope_preserves_shape():
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=128, base=10000.0)
    # x: (batch, n_heads, seq_len, head_dim)
    x = torch.randn(2, 4, 64, 32)
    rotated = apply_rope(x, cos[:64], sin[:64])
    assert rotated.shape == x.shape


def test_apply_rope_position_zero_is_identity():
    """RoPE at position 0 means rotation by 0 radians — no change."""
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=128, base=10000.0)
    x = torch.randn(2, 4, 1, 32)  # only position 0
    rotated = apply_rope(x, cos[:1], sin[:1])
    assert torch.allclose(rotated, x, atol=1e-6)


def test_apply_rope_preserves_norm():
    """Rotation preserves vector length. Norm before == norm after."""
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=128, base=10000.0)
    x = torch.randn(2, 4, 64, 32)
    rotated = apply_rope(x, cos[:64], sin[:64])
    norm_before = x.pow(2).sum(dim=-1)
    norm_after = rotated.pow(2).sum(dim=-1)
    assert torch.allclose(norm_before, norm_after, atol=1e-5)


from model import Attention


def test_attention_preserves_shape():
    attn = Attention(embed_dim=64, n_heads=4, max_seq_len=128, dropout=0.0)
    x = torch.randn(2, 32, 64)
    y = attn(x)
    assert y.shape == x.shape


def test_attention_is_causal():
    """Token at position t must not depend on positions > t.

    Test by changing token at position T-1 and checking that outputs at
    positions < T-1 are unchanged.
    """
    torch.manual_seed(0)
    attn = Attention(embed_dim=64, n_heads=4, max_seq_len=128, dropout=0.0)
    attn.eval()

    x1 = torch.randn(1, 32, 64)
    x2 = x1.clone()
    x2[0, 31, :] = torch.randn(64)  # change only the last token

    with torch.no_grad():
        y1 = attn(x1)
        y2 = attn(x2)

    # Positions 0..30 should be identical between y1 and y2
    assert torch.allclose(y1[:, :31, :], y2[:, :31, :], atol=1e-5)
    # Position 31 should differ
    assert not torch.allclose(y1[:, 31, :], y2[:, 31, :], atol=1e-5)


def test_attention_rejects_seq_longer_than_max():
    """RoPE cache is precomputed for max_seq_len; longer inputs would
    index past the cache."""
    attn = Attention(embed_dim=64, n_heads=4, max_seq_len=64, dropout=0.0)
    x = torch.randn(1, 65, 64)
    import pytest as _pytest
    with _pytest.raises((IndexError, RuntimeError, AssertionError)):
        attn(x)


from model import SwiGLU


def test_swiglu_preserves_shape():
    ffn = SwiGLU(embed_dim=64, ffn_dim=256)
    x = torch.randn(2, 32, 64)
    y = ffn(x)
    assert y.shape == x.shape


def test_swiglu_has_no_biases():
    ffn = SwiGLU(embed_dim=64, ffn_dim=256)
    for name, module in ffn.named_modules():
        if isinstance(module, nn.Linear):
            assert module.bias is None, f"{name} has a bias; design says no biases"


def test_swiglu_gate_zero_produces_zero():
    """If gate_proj(x) is 0, silu(0) = 0, so silu(gate)*up = 0, so output = 0."""
    ffn = SwiGLU(embed_dim=64, ffn_dim=256)
    with torch.no_grad():
        ffn.gate_proj.weight.zero_()
    x = torch.randn(2, 32, 64)
    y = ffn(x)
    assert torch.allclose(y, torch.zeros_like(y), atol=1e-6)


from model import TransformerBlock


def test_transformer_block_preserves_shape():
    block = TransformerBlock(
        embed_dim=64, n_heads=4, ffn_dim=256, max_seq_len=128, dropout=0.0
    )
    x = torch.randn(2, 32, 64)
    y = block(x)
    assert y.shape == x.shape


def test_transformer_block_residual():
    """With all sub-layer outputs zeroed, output should equal input
    (residual passes through)."""
    torch.manual_seed(0)
    block = TransformerBlock(
        embed_dim=64, n_heads=4, ffn_dim=256, max_seq_len=128, dropout=0.0
    )
    # Zero out the output projections of attention and FFN so they
    # produce zero — residuals should make output == input.
    with torch.no_grad():
        block.attn.o_proj.weight.zero_()
        block.ffn.down_proj.weight.zero_()
    x = torch.randn(2, 32, 64)
    block.eval()
    with torch.no_grad():
        y = block(x)
    assert torch.allclose(y, x, atol=1e-5)


from model import Transformer

from pretrain_config import PretrainConfig


def test_transformer_output_shape_is_logits():
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    x = torch.randint(0, 64, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 64)


def test_transformer_tied_embeddings():
    """Input embedding and output head share the same parameter."""
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    # The lm_head.weight is the same Tensor object as embed.weight
    assert model.lm_head.weight is model.embed.weight


def test_transformer_param_count_is_about_10m_with_default_config():
    """Sanity: full-config model is roughly 10M params per the README."""
    cfg = PretrainConfig()
    model = Transformer(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    # Tied embeddings means the embedding+head shows up once, not twice.
    # ~10M target with some headroom each side.
    assert 8_000_000 < n_params < 14_000_000, f"got {n_params}"


def test_transformer_no_biases():
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            assert m.bias is None, f"{name} has a bias"


def test_initialized_weight_std_is_about_002():
    """After init_weights, linear and embedding weights have std ~0.02."""
    cfg = PretrainConfig(
        vocab_size=512, context_length=64, embed_dim=128, n_layers=4,
        n_heads=4, ffn_dim=256, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)

    # Check a couple of layers
    embed_std = model.embed.weight.std().item()
    assert 0.015 < embed_std < 0.025

    first_q = model.blocks[0].attn.q_proj.weight.std().item()
    assert 0.015 < first_q < 0.025


def test_initialized_rmsnorm_weights_are_ones():
    cfg = PretrainConfig(
        vocab_size=512, context_length=64, embed_dim=128, n_layers=4,
        n_heads=4, ffn_dim=256, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)

    assert torch.all(model.final_norm.weight == 1.0)
    for block in model.blocks:
        assert torch.all(block.norm1.weight == 1.0)
        assert torch.all(block.norm2.weight == 1.0)
