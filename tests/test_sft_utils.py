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


from sft_config import SFTConfig
from model import Transformer
from pretrain_utils import build_optimizer
from sft_data import encode_sft_record
from sft_utils import do_sft_train_step


def _three_records(tok):
    """Build three encoded records using the given tokenizer."""
    qa = [
        {"prompt": "Q: what is React?\nA:", "response": " a library"},
        {"prompt": "Q: what is JSX?\nA:", "response": " html in JS"},
        {"prompt": "Q: what is a hook?\nA:", "response": " a React feature"},
    ]
    return [encode_sft_record(r, tok) for r in qa]


def test_do_sft_train_step_decreases_loss_on_overfit(tmp_path):
    """Run several SFT steps on the same fixed batch; the masked loss
    should drop substantially (overfit)."""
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
        ["Q: what is React? A: a library", "Q: what is JSX? A: html in JS",
         "Q: what is a hook? A: a React feature"],
        trainer=trainer,
    )
    pad_id = tok.token_to_id("<pad>")
    records = _three_records(tok)

    cfg = SFTConfig(
        vocab_size=400, context_length=64, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
        batch_size=3, grad_accum_steps=1,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    optimizer = build_optimizer(
        model, learning_rate=1e-3, weight_decay=0.0, betas=(0.9, 0.95),
    )

    # Fixed batch
    from sft_data import pad_batch
    x, y, mask = pad_batch(records, pad_id)

    # Initial loss
    from sft_utils import masked_cross_entropy
    initial_logits = model(x)
    initial_loss = masked_cross_entropy(initial_logits, y, mask).item()

    for _ in range(20):
        do_sft_train_step(
            model, optimizer, cfg, records, pad_id, device="cpu",
            batches_override=(x, y, mask),
        )

    final_logits = model(x)
    final_loss = masked_cross_entropy(final_logits, y, mask).item()
    assert final_loss < initial_loss - 0.5, (
        f"loss did not drop enough: {initial_loss} -> {final_loss}"
    )


from sft_utils import evaluate_sft


def test_evaluate_sft_returns_float(tmp_path):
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
    tok.train_from_iterator(["Q: q? A: a", "Q: x? A: y"] * 30, trainer=trainer)
    pad_id = tok.token_to_id("<pad>")
    records = _three_records(tok)

    cfg = SFTConfig(
        vocab_size=400, context_length=64, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
        batch_size=3,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)

    val_loss = evaluate_sft(
        model, records, cfg, pad_id, device="cpu", eval_iters=3,
    )
    assert isinstance(val_loss, float)
    assert val_loss > 0  # untrained model on random tokens


from sft_utils import sample_qa_completions


def test_sample_qa_completions_returns_three_strings(tmp_path):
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
        ["Q: what is useEffect? A: a hook"] * 50, trainer=trainer,
    )
    cfg = SFTConfig(
        vocab_size=400, context_length=64, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)

    samples = sample_qa_completions(
        model, tok, cfg, device="cpu",
        max_new_tokens=10, temperature=1.0, top_k=5,
    )
    assert len(samples) == 3
    for prompt, completion in samples:
        assert isinstance(prompt, str)
        assert isinstance(completion, str)
        assert prompt.startswith("Q: ")


from sft_utils import save_sft_checkpoint, load_sft_checkpoint, load_base_for_sft


def test_save_load_sft_checkpoint_round_trip(tmp_path):
    cfg = SFTConfig(
        vocab_size=64, context_length=8, embed_dim=16, n_layers=1,
        n_heads=2, ffn_dim=32, dropout=0.0,
    )
    model = Transformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, 64, (2, 4))
    model(x).sum().backward()
    optimizer.step()

    p = tmp_path / "sft.pt"
    save_sft_checkpoint(
        model=model, optimizer=optimizer, step=42, epoch=1,
        cfg=cfg, best_val_loss=2.5,
        path=str(p), tokenizer_path="checkpoints/tokenizer.json",
    )
    assert p.exists()

    model2 = Transformer(cfg)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    step, epoch, best = load_sft_checkpoint(str(p), model2, optimizer2)
    assert step == 42
    assert epoch == 1
    assert best == 2.5
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_load_base_for_sft_loads_weights_only(tmp_path):
    """load_base_for_sft must accept a Stage 2 checkpoint (no `epoch` field)
    and load just the model state dict, leaving the optimizer untouched."""
    from pretrain_utils import save_checkpoint
    cfg = SFTConfig(
        vocab_size=64, context_length=8, embed_dim=16, n_layers=1,
        n_heads=2, ffn_dim=32, dropout=0.0,
    )
    model = Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    p = tmp_path / "base_best.pt"
    save_checkpoint(
        model=model, optimizer=opt, step=5500, config=cfg,
        best_val_loss=0.97, path=str(p),
        tokenizer_path="checkpoints/tokenizer.json",
    )

    model2 = Transformer(cfg)
    load_base_for_sft(str(p), model2)
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)
