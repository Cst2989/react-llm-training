import torch

from model import RMSNorm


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
