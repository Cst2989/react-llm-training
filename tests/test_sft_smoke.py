"""End-to-end smoke for Stage 3: tiny model + tiny SFT corpus + a few
epochs; assert masked loss drops well below the random-init baseline."""
import json
import math

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from model import Transformer
from pretrain_utils import build_optimizer, cosine_lr_with_warmup
from sft_config import SFTConfig
from sft_data import load_sft_records
from sft_utils import do_sft_train_step, evaluate_sft, masked_cross_entropy


REACT_QA = [
    {"prompt": "Q: What is useState?\nA:",
     "response": " A React hook that lets a component remember a value between renders."},
    {"prompt": "Q: What is useEffect?\nA:",
     "response": " A React hook that runs code after a component renders."},
    {"prompt": "Q: What is useMemo?\nA:",
     "response": " A React hook that stores a calculation result between renders."},
    {"prompt": "Q: What is useCallback?\nA:",
     "response": " A React hook that stores a function reference between renders."},
    {"prompt": "Q: What are props?\nA:",
     "response": " Values passed from a parent component to a child component."},
]


def _build_tiny_tokenizer(path: str) -> None:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=512,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    corpus = [r["prompt"] + r["response"] for r in REACT_QA] * 30
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.save(path)


def test_sft_smoke_loss_drops(tmp_path):
    """Tiny SFT run; expect masked loss to drop noticeably below initial."""
    torch.manual_seed(0)

    tok_path = tmp_path / "tok.json"
    _build_tiny_tokenizer(str(tok_path))

    sft_path = tmp_path / "sft.jsonl"
    with open(sft_path, "w") as f:
        for _ in range(20):
            for r in REACT_QA:
                f.write(json.dumps(r) + "\n")

    train_records, val_records = load_sft_records(
        sft_path=str(sft_path),
        tokenizer_path=str(tok_path),
        val_fraction=0.1,
        seed=42,
        context_length=128,
    )

    cfg = SFTConfig(
        vocab_size=512, context_length=128, embed_dim=64, n_layers=4,
        n_heads=2, ffn_dim=128, dropout=0.0,
        batch_size=4, grad_accum_steps=1, epochs=2,
        learning_rate=1e-3, min_learning_rate=1e-4, grad_clip=1.0,
        warmup_steps=20,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    optimizer = build_optimizer(
        model, cfg.learning_rate, cfg.weight_decay, (cfg.beta1, cfg.beta2),
    )
    tok = Tokenizer.from_file(str(tok_path))
    pad_id = tok.token_to_id("<pad>")

    # Initial val loss
    initial_loss = evaluate_sft(model, val_records, cfg, pad_id, "cpu", eval_iters=5)

    steps_per_epoch = max(1, len(train_records) // cfg.batch_size)
    max_steps = steps_per_epoch * cfg.epochs
    step = 0
    for epoch in range(cfg.epochs):
        for _ in range(steps_per_epoch):
            lr = cosine_lr_with_warmup(
                step, cfg.learning_rate, cfg.min_learning_rate,
                cfg.warmup_steps, max_steps,
            )
            for g in optimizer.param_groups:
                g["lr"] = lr
            do_sft_train_step(
                model, optimizer, cfg, train_records, pad_id, device="cpu",
            )
            step += 1

    final_loss = evaluate_sft(model, val_records, cfg, pad_id, "cpu", eval_iters=5)
    print(f"smoke initial: {initial_loss:.4f}  final: {final_loss:.4f}")
    assert final_loss < initial_loss - 0.5, (
        f"loss did not drop: {initial_loss:.4f} -> {final_loss:.4f}"
    )
