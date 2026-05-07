"""End-to-end smoke for Stage 2: train a tiny model on a tiny corpus for
~100 steps; assert loss drops well below random-init baseline."""
import json
import math

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from data_utils import split_train_val
from model import Transformer
from pretrain_config import PretrainConfig
from pretrain_utils import build_optimizer, cosine_lr_with_warmup, do_train_step


REACT_PROSE = [
    "useState is a React hook that lets a component remember a value between renders.",
    "useEffect runs code after a component renders.",
    "useMemo stores the result of a calculation between renders.",
    "useCallback stores a function between renders.",
    "useRef stores a value that persists between renders.",
    "Props are values passed from a parent component to a child component.",
    "React.memo wraps a component to stop it from re-rendering.",
    "Lifting state up means moving state to a parent component.",
    "A key prop helps React tell apart items in a list.",
    "Conditional rendering shows different output based on state or props.",
]


def _build_tiny_tokenizer(path: str, vocab_size: int = 1024) -> None:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([s for s in REACT_PROSE for _ in range(20)], trainer=trainer)
    tok.save(path)


def test_pretrain_smoke_loss_drops(tmp_path):
    """Train 200 steps on a tiny corpus; expect loss well below ln(vocab)."""
    torch.manual_seed(0)

    # Tiny tokenizer
    tok_path = tmp_path / "tok.json"
    _build_tiny_tokenizer(str(tok_path), vocab_size=512)

    # Tiny prose corpus: 200 lines of synthetic React content
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        for _ in range(20):
            for text in REACT_PROSE:
                f.write(json.dumps({"text": text}) + "\n")

    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"
    train_tokens, val_tokens = split_train_val(
        prose_path=str(prose_path),
        tokenizer_path=str(tok_path),
        train_path=str(train_path),
        val_path=str(val_path),
    )

    # Tiny model — 4 layers, 64 dim, 2 heads
    cfg = PretrainConfig(
        vocab_size=512, context_length=32, embed_dim=64, n_layers=4,
        n_heads=2, ffn_dim=128, dropout=0.0,
        batch_size=8, grad_accum_steps=1, max_steps=200, warmup_steps=20,
        learning_rate=3e-3, min_learning_rate=3e-4, grad_clip=1.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    optimizer = build_optimizer(
        model, cfg.learning_rate, cfg.weight_decay, (cfg.beta1, cfg.beta2),
    )

    initial_loss = math.log(cfg.vocab_size)  # uniform-distribution baseline

    last_loss = float("inf")
    for step in range(cfg.max_steps):
        lr = cosine_lr_with_warmup(
            step, cfg.learning_rate, cfg.min_learning_rate,
            cfg.warmup_steps, cfg.max_steps,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr
        loss, _ = do_train_step(model, optimizer, cfg, train_tokens, device="cpu")
        last_loss = loss

    # 200 steps on 200 lines of repeating prose: should overfit substantially
    print(f"smoke final loss: {last_loss:.4f} (initial: {initial_loss:.4f})")
    assert last_loss < initial_loss - 1.0, (
        f"loss did not drop enough: {initial_loss:.4f} -> {last_loss:.4f}"
    )
