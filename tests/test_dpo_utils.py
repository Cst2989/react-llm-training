import math

import torch
import torch.nn as nn

from dpo_utils import dpo_loss, get_response_logprobs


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


def test_dpo_loss_when_policy_equals_reference_is_log2():
    """If policy and reference are identical, both logratios are 0, the
    margin is 0, and the loss is -log(sigmoid(0)) = log(2) ≈ 0.6931."""
    pol_chosen = torch.tensor([1.0, 2.0])
    pol_rejected = torch.tensor([0.5, 1.5])
    # Reference equal to policy
    loss, diag = dpo_loss(
        pol_chosen, pol_chosen.clone(),
        pol_rejected, pol_rejected.clone(),
        beta=0.1,
    )
    assert torch.isclose(loss, torch.tensor(math.log(2.0)), atol=1e-4)
    assert torch.isclose(diag["chosen_logratio"].mean(), torch.tensor(0.0))
    assert torch.isclose(diag["rejected_logratio"].mean(), torch.tensor(0.0))
    assert torch.isclose(diag["margin"].mean(), torch.tensor(0.0))


def test_dpo_loss_when_policy_strongly_prefers_chosen_loss_is_small():
    """Policy log-prob on chosen is much higher relative to reference than
    on rejected. Margin is positive and large, loss is small."""
    pol_chosen = torch.tensor([10.0])
    ref_chosen = torch.tensor([0.0])
    pol_rejected = torch.tensor([0.0])
    ref_rejected = torch.tensor([0.0])
    loss, diag = dpo_loss(pol_chosen, ref_chosen, pol_rejected, ref_rejected, beta=0.1)
    assert loss.item() < 0.5  # well below log(2)
    assert diag["margin"].item() == 10.0
    assert diag["reward_accuracy"].item() == 1.0


def test_dpo_loss_reward_accuracy_is_fraction_with_positive_margin():
    """Half-positive, half-negative margins => reward_accuracy 0.5."""
    pol_chosen = torch.tensor([1.0, 0.0])
    ref_chosen = torch.tensor([0.0, 0.0])
    pol_rejected = torch.tensor([0.0, 1.0])
    ref_rejected = torch.tensor([0.0, 0.0])
    _, diag = dpo_loss(pol_chosen, ref_chosen, pol_rejected, ref_rejected, beta=0.1)
    # margin = [1.0, -1.0] => half above 0
    assert diag["reward_accuracy"].item() == 0.5
