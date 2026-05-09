import torch
import torch.nn as nn

from dpo_utils import get_response_logprobs


class _IdentityModel(nn.Module):
    """Toy model: returns logits where logits[..., target_id] is always large.
    Useful for math sanity checks."""
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.scale = nn.Parameter(torch.tensor(1.0))  # so it has params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        logits = torch.zeros(B, T, self.vocab_size)
        # At position t, predict that the next token is x[t+1] with high probability.
        # We set logits[..., t, x[t+1]] high so that, after the shift,
        # softmax([..., target]) is near 1.
        for b in range(B):
            for t in range(T - 1):
                logits[b, t, x[b, t + 1]] = 100.0
        return logits


def test_get_response_logprobs_returns_one_value_per_row():
    V = 16
    model = _IdentityModel(V)
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 0, 0]], dtype=torch.int64)
    response_mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 1, 0, 0]], dtype=torch.int64)
    out = get_response_logprobs(model, input_ids, response_mask)
    assert out.shape == (2,)


def test_get_response_logprobs_perfect_prediction_is_zero():
    """If logits put all mass on the correct token, the log-prob per token
    is ~0, so the sum is ~0."""
    V = 16
    model = _IdentityModel(V)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    response_mask = torch.tensor([[0, 0, 1, 1, 1]], dtype=torch.int64)
    out = get_response_logprobs(model, input_ids, response_mask)
    # Each masked position contributes ~0; sum should be ~0
    assert out.item() > -0.01


def test_get_response_logprobs_only_sums_response_positions():
    """Two rows that differ only in the prompt region should produce the
    same response logprob (because the prompt is masked out)."""
    V = 16
    model = _IdentityModel(V)
    # Both rows have response = [4, 5], prompt differs
    a = torch.tensor([[1, 2, 4, 5]], dtype=torch.int64)
    b = torch.tensor([[7, 9, 4, 5]], dtype=torch.int64)
    mask = torch.tensor([[0, 0, 1, 1]], dtype=torch.int64)
    la = get_response_logprobs(model, a, mask)
    lb = get_response_logprobs(model, b, mask)
    # Identical response tokens at identical positions => identical logprob
    assert torch.isclose(la, lb, atol=1e-5)
