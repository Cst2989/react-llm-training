import math

import torch
import torch.nn as nn

from model import RMSNorm
from pretrain_utils import build_optimizer, cosine_lr_with_warmup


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


def test_lr_at_step_zero_is_zero():
    lr = cosine_lr_with_warmup(
        step=0, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert lr == 0.0


def test_lr_at_warmup_end_is_max_lr():
    lr = cosine_lr_with_warmup(
        step=1000, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert math.isclose(lr, 3e-4, rel_tol=1e-6)


def test_lr_at_max_steps_is_min_lr():
    lr = cosine_lr_with_warmup(
        step=50000, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert math.isclose(lr, 3e-5, rel_tol=1e-6)


def test_lr_after_max_steps_clamps_to_min():
    lr = cosine_lr_with_warmup(
        step=99999, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert lr == 3e-5


def test_lr_in_warmup_is_linear():
    """At halfway through warmup, lr should be max_lr/2."""
    lr = cosine_lr_with_warmup(
        step=500, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert math.isclose(lr, 1.5e-4, rel_tol=1e-6)
