import torch
import torch.nn as nn

from model import RMSNorm
from pretrain_utils import build_optimizer


def test_build_optimizer_separates_decay_and_no_decay():
    # A model with one Linear (should decay) and one RMSNorm (should not)
    model = nn.Sequential(
        nn.Linear(8, 8, bias=False),
        RMSNorm(8),
        nn.Linear(8, 4, bias=False),
    )
    opt = build_optimizer(
        model, learning_rate=1e-3, weight_decay=0.1, betas=(0.9, 0.95),
    )
    assert isinstance(opt, torch.optim.AdamW)
    # Two param groups: one with weight_decay > 0, one with weight_decay 0
    decays = [g["weight_decay"] for g in opt.param_groups]
    assert 0.1 in decays
    assert 0.0 in decays


def test_build_optimizer_rmsnorm_in_no_decay_group():
    model = nn.Sequential(
        nn.Linear(8, 8, bias=False),
        RMSNorm(8),
    )
    opt = build_optimizer(
        model, learning_rate=1e-3, weight_decay=0.1, betas=(0.9, 0.95),
    )
    no_decay_group = next(g for g in opt.param_groups if g["weight_decay"] == 0.0)
    # The RMSNorm weight should be in the no-decay group
    rmsnorm_param = model[1].weight
    assert any(p is rmsnorm_param for p in no_decay_group["params"])
