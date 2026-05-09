import torch
import torch.nn.functional as F

from chat_utils import top_p_filter


def test_top_p_uniform_distribution_keeps_almost_everything():
    """When all tokens are equally likely, top_p=0.9 keeps tokens whose
    cumulative probability is below 0.9 plus the first one that crosses."""
    V = 10
    logits = torch.zeros(1, V)  # uniform
    out = top_p_filter(logits.clone(), top_p=0.9)
    n_kept = (out[0] > float("-inf")).sum().item()
    # With uniform 10-token distribution (each prob = 0.1), 9 tokens fit
    # before cumulative crosses 0.9.
    assert n_kept == 9


def test_top_p_dominant_token_keeps_only_one():
    """When one token has overwhelming probability, top_p=0.9 keeps just it."""
    V = 10
    logits = torch.full((1, V), -100.0)
    logits[0, 3] = 100.0  # token 3 has near-1 probability
    out = top_p_filter(logits.clone(), top_p=0.9)
    n_kept = (out[0] > float("-inf")).sum().item()
    assert n_kept == 1
    assert out[0, 3].item() > float("-inf")


def test_top_p_passthrough_when_p_is_one():
    """top_p=1.0 should keep every token (nothing filtered)."""
    V = 8
    logits = torch.randn(1, V)
    out = top_p_filter(logits.clone(), top_p=1.0)
    assert (out > float("-inf")).all().item()
