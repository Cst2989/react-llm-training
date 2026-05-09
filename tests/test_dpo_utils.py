import copy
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


from dpo_config import DPOConfig
from model import Transformer
from pretrain_utils import build_optimizer
from dpo_data import encode_dpo_record
from dpo_utils import do_dpo_train_step


def _three_dpo_records(tok):
    triples = [
        {"prompt": "Q: useState?\nA:", "chosen": " a hook", "rejected": " a class component"},
        {"prompt": "Q: useEffect?\nA:", "chosen": " runs after render", "rejected": " runs before render"},
        {"prompt": "Q: useMemo?\nA:", "chosen": " caches a value", "rejected": " makes things slower"},
    ]
    return [encode_dpo_record(r, tok) for r in triples]


def test_do_dpo_train_step_increases_margin_on_overfit(tmp_path):
    """Several steps on a fixed batch should grow the margin (chosen
    logratio minus rejected logratio)."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.trainers import BpeTrainer

    torch.manual_seed(0)
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=400,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(
        ["Q: useState? A: a hook", "Q: useEffect? A: runs after render",
         "Q: useMemo? A: caches a value"],
        trainer=trainer,
    )
    pad_id = tok.token_to_id("<pad>")
    records = _three_dpo_records(tok)

    cfg = DPOConfig(
        vocab_size=400, context_length=64, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
        batch_size=3, grad_accum_steps=1,
        learning_rate=1e-3,  # higher than real DPO so the test moves fast
    )
    policy = Transformer(cfg)
    policy.apply(policy._init_weights)
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad = False
    reference.eval()

    optimizer = build_optimizer(
        policy, learning_rate=cfg.learning_rate, weight_decay=0.0,
        betas=(cfg.beta1, cfg.beta2),
    )

    # Fixed batch
    from dpo_data import pad_dpo_batch
    c_ids, c_mask, r_ids, r_mask = pad_dpo_batch(records, pad_id)

    # Run 30 steps; track margin
    initial_margin = None
    final_margin = None
    for i in range(30):
        loss, diag = do_dpo_train_step(
            policy, reference, optimizer, cfg, records, pad_id, device="cpu",
            batches_override=(c_ids, c_mask, r_ids, r_mask),
        )
        if i == 0:
            initial_margin = diag["margin"].mean().item()
        final_margin = diag["margin"].mean().item()

    # Margin should grow
    assert final_margin > initial_margin + 0.5, (
        f"margin did not grow enough: {initial_margin} -> {final_margin}"
    )


from dpo_utils import evaluate_dpo


def test_evaluate_dpo_returns_three_floats(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.trainers import BpeTrainer

    torch.manual_seed(0)
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=400,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(["Q: q? A: c", "Q: q? A: r"] * 30, trainer=trainer)
    pad_id = tok.token_to_id("<pad>")
    records = _three_dpo_records(tok)

    cfg = DPOConfig(
        vocab_size=400, context_length=64, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0, batch_size=3,
    )
    policy = Transformer(cfg)
    policy.apply(policy._init_weights)
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad = False
    reference.eval()

    loss, margin, accuracy = evaluate_dpo(
        policy, reference, records, cfg, pad_id, device="cpu", eval_iters=3,
    )
    # When policy == reference exactly, loss is log(2) and margin is 0
    assert isinstance(loss, float)
    assert isinstance(margin, float)
    assert isinstance(accuracy, float)
    assert abs(loss - math.log(2.0)) < 1e-3
    assert abs(margin) < 1e-4


from dpo_utils import save_dpo_checkpoint, load_dpo_checkpoint, load_sft_for_dpo


def test_save_load_dpo_checkpoint_round_trip(tmp_path):
    cfg = DPOConfig(
        vocab_size=64, context_length=8, embed_dim=16, n_layers=1,
        n_heads=2, ffn_dim=32, dropout=0.0,
    )
    policy = Transformer(cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 4))
    policy(x).sum().backward()
    optimizer.step()

    p = tmp_path / "dpo.pt"
    save_dpo_checkpoint(
        policy_model=policy, optimizer=optimizer, step=42,
        cfg=cfg, best_val_loss=0.5,
        path=str(p), tokenizer_path="checkpoints/tokenizer.json",
        reference_checkpoint="checkpoints/sft_best.pt",
    )
    assert p.exists()

    policy2 = Transformer(cfg)
    optimizer2 = torch.optim.AdamW(policy2.parameters(), lr=1e-3)
    step, best = load_dpo_checkpoint(str(p), policy2, optimizer2)
    assert step == 42
    assert best == 0.5
    for p1, p2 in zip(policy.parameters(), policy2.parameters()):
        assert torch.equal(p1, p2)


def test_load_sft_for_dpo_loads_both_models(tmp_path):
    """load_sft_for_dpo loads the SFT weights into the policy AND the
    reference, then freezes the reference."""
    from sft_config import SFTConfig
    from sft_utils import save_sft_checkpoint
    cfg = DPOConfig(
        vocab_size=64, context_length=8, embed_dim=16, n_layers=1,
        n_heads=2, ffn_dim=32, dropout=0.0,
    )
    sft_cfg = SFTConfig(
        vocab_size=64, context_length=8, embed_dim=16, n_layers=1,
        n_heads=2, ffn_dim=32, dropout=0.0,
    )
    source = Transformer(sft_cfg)
    opt = torch.optim.AdamW(source.parameters(), lr=1e-3)
    p = tmp_path / "sft_best.pt"
    save_sft_checkpoint(
        model=source, optimizer=opt, step=150, epoch=2,
        cfg=sft_cfg, best_val_loss=1.85,
        path=str(p), tokenizer_path="checkpoints/tokenizer.json",
    )

    policy = Transformer(cfg)
    reference = Transformer(cfg)
    load_sft_for_dpo(str(p), policy, reference)

    # Both copies have the same weights as the source
    for ps, pp in zip(source.parameters(), policy.parameters()):
        assert torch.equal(ps, pp)
    for ps, pr in zip(source.parameters(), reference.parameters()):
        assert torch.equal(ps, pr)
    # Reference is frozen
    for pr in reference.parameters():
        assert pr.requires_grad is False
