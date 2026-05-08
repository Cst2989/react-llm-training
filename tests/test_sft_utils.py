import torch
import torch.nn as nn

from sft_utils import masked_cross_entropy


def test_masked_loss_ignores_zeros_in_mask():
    """When the mask is all 1s, the result equals plain cross-entropy.
    When some positions are masked out, those positions don't contribute."""
    torch.manual_seed(0)
    B, T, V = 2, 4, 8
    logits = torch.randn(B, T, V)
    targets = torch.randint(0, V, (B, T))

    # All-ones mask: should equal regular cross_entropy
    mask = torch.ones(B, T, dtype=torch.int64)
    masked = masked_cross_entropy(logits, targets, mask)
    plain = torch.nn.functional.cross_entropy(
        logits.view(-1, V), targets.view(-1),
    )
    assert torch.isclose(masked, plain, atol=1e-5)


def test_masked_loss_zero_mask_returns_zero_or_nan():
    """If the mask is all zeros, the loss should be 0 (we guard against
    divide-by-zero by returning 0 in that case)."""
    B, T, V = 2, 4, 8
    logits = torch.randn(B, T, V)
    targets = torch.randint(0, V, (B, T))
    mask = torch.zeros(B, T, dtype=torch.int64)
    loss = masked_cross_entropy(logits, targets, mask)
    assert loss.item() == 0.0


def test_masked_loss_only_counts_masked_positions():
    """A masked-out token can have terrible logits without affecting the
    loss; only the mask=1 position counts."""
    torch.manual_seed(0)
    V = 8
    # Two positions: position 0 has correct prediction; position 1 has
    # very wrong prediction. With mask=[1, 0], only pos 0 counts.
    logits = torch.zeros(1, 2, V)
    logits[0, 0, 3] = 100.0  # huge prob on correct token at pos 0
    logits[0, 1, 0] = 100.0  # huge prob on WRONG token at pos 1
    targets = torch.tensor([[3, 7]])  # at pos 1, expected token is 7
    mask = torch.tensor([[1, 0]], dtype=torch.int64)
    loss = masked_cross_entropy(logits, targets, mask)
    # Only position 0 counts, and pos 0 has perfect prediction => loss ~ 0
    assert loss.item() < 0.01
