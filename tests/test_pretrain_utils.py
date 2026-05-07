import math
from dataclasses import asdict

import torch
import torch.nn as nn

from model import RMSNorm
from pretrain_utils import build_optimizer, cosine_lr_with_warmup
from pretrain_config import PretrainConfig
from model import Transformer
from pretrain_utils import generate
from pretrain_utils import save_checkpoint, load_checkpoint
from data_utils import get_batch
from pretrain_utils import do_train_step, evaluate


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


def test_generate_returns_correct_token_count():
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.eval()
    prompt = torch.tensor([[1, 5, 7]], dtype=torch.int64)  # (1, 3)
    out = generate(model, prompt, max_new_tokens=10, temperature=1.0, top_k=5)
    # Output is the prompt + 10 new tokens
    assert out.shape == (1, 13)
    # First 3 tokens unchanged
    assert torch.equal(out[0, :3], prompt[0])


def test_generate_respects_top_k():
    """With top_k=1 and temperature=1, output is deterministic given seed."""
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    model.eval()
    prompt = torch.tensor([[1, 5, 7]], dtype=torch.int64)

    torch.manual_seed(0)
    out_a = generate(model, prompt, max_new_tokens=10, temperature=1.0, top_k=1)
    torch.manual_seed(0)
    out_b = generate(model, prompt, max_new_tokens=10, temperature=1.0, top_k=1)
    assert torch.equal(out_a, out_b)


def test_generate_truncates_prompt_to_context_length():
    """If prompt is longer than context_length, only the last context_length
    tokens are used (the model can't see further back)."""
    cfg = PretrainConfig(
        vocab_size=64, context_length=8, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.eval()
    long_prompt = torch.tensor([[i for i in range(20)]], dtype=torch.int64)
    out = generate(model, long_prompt, max_new_tokens=3, temperature=1.0, top_k=5)
    # Output is 23 tokens (20 prompt + 3 new). Generation works without
    # crashing despite prompt > context_length.
    assert out.shape == (1, 23)


def test_save_and_load_checkpoint_round_trip(tmp_path):
    cfg = PretrainConfig(
        vocab_size=64, context_length=8, embed_dim=16, n_layers=1,
        n_heads=2, ffn_dim=32, dropout=0.0,
    )
    model = Transformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Step the optimizer so its state is non-trivial
    x = torch.randint(0, 64, (2, 4))
    y = model(x).sum()
    y.backward()
    optimizer.step()

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=42,
        config=cfg,
        best_val_loss=2.5,
        path=str(ckpt_path),
        tokenizer_path="checkpoints/tokenizer.json",
    )
    assert ckpt_path.exists()

    # Build a fresh model and optimizer, load the checkpoint
    model2 = Transformer(cfg)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    step, best = load_checkpoint(str(ckpt_path), model2, optimizer2)

    assert step == 42
    assert best == 2.5
    # Weights should match
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_do_train_step_decreases_loss_on_overfit():
    """One step on a tiny corpus, then check that a second forward pass
    shows lower loss on the same batch (i.e., the optimizer actually
    moved the weights in the right direction)."""
    torch.manual_seed(0)
    cfg = PretrainConfig(
        vocab_size=64, context_length=16, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
        batch_size=4, grad_accum_steps=1, grad_clip=1.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    optimizer = build_optimizer(
        model, learning_rate=1e-3, weight_decay=0.0, betas=(0.9, 0.95),
    )

    tokens = torch.randint(0, 64, (10000,), dtype=torch.int64)

    # Get a fixed batch and compute initial loss
    torch.manual_seed(1)
    x, y = get_batch(tokens, batch_size=4, context_length=16, device="cpu")
    initial_logits = model(x)
    initial_loss = nn.functional.cross_entropy(
        initial_logits.view(-1, 64), y.view(-1),
    )

    # Run several optimizer steps on the SAME batch to overfit
    for _ in range(20):
        do_train_step(
            model=model, optimizer=optimizer, cfg=cfg, tokens=tokens,
            device="cpu", batches_override=(x, y),
        )

    final_logits = model(x)
    final_loss = nn.functional.cross_entropy(
        final_logits.view(-1, 64), y.view(-1),
    )
    assert final_loss.item() < initial_loss.item() - 0.5, (
        f"loss did not drop: {initial_loss.item()} -> {final_loss.item()}"
    )


def test_evaluate_returns_mean_loss():
    cfg = PretrainConfig(
        vocab_size=64, context_length=16, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
        eval_iters=3,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    val_tokens = torch.randint(0, 64, (1000,), dtype=torch.int64)

    val_loss = evaluate(model, val_tokens, cfg, device="cpu")
    # Random init on random tokens: loss is around log(vocab_size) = 4.16
    assert 3.0 < val_loss < 6.0
    assert isinstance(val_loss, float)
