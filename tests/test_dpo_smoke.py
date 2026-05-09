"""End-to-end smoke for Stage 4: tiny model + tiny preference data + a
few steps. Asserts the margin grows from start to finish."""
import copy
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from model import Transformer
from pretrain_utils import build_optimizer, cosine_lr_with_warmup
from dpo_config import DPOConfig
from dpo_data import load_dpo_records
from dpo_utils import do_dpo_train_step, evaluate_dpo


REACT_PAIRS = [
    {"prompt": "Q: What is useState?\nA:",
     "chosen": " A React hook that lets a component remember a value.",
     "rejected": " A class component method called by React when state changes."},
    {"prompt": "Q: What is useEffect?\nA:",
     "chosen": " A React hook that runs code after a component renders.",
     "rejected": " A method on the component that runs before the render."},
    {"prompt": "Q: How do I prevent unnecessary re-renders?\nA:",
     "chosen": " Wrap the component with React.memo and stabilize prop references.",
     "rejected": " Use shouldComponentUpdate in a class component."},
    {"prompt": "Q: When should I use useMemo?\nA:",
     "chosen": " When a calculation is expensive and its inputs do not change often.",
     "rejected": " On every value because it always makes the app faster."},
    {"prompt": "Q: What are props?\nA:",
     "chosen": " Values passed from a parent component to a child component.",
     "rejected": " Internal class fields that the child reads from this.props."},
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
    corpus = [r["prompt"] + r["chosen"] for r in REACT_PAIRS] * 20
    corpus += [r["prompt"] + r["rejected"] for r in REACT_PAIRS] * 20
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.save(path)


def test_dpo_smoke_margin_grows(tmp_path):
    """Tiny DPO run: margin should grow from ~0 toward positive."""
    torch.manual_seed(0)

    tok_path = tmp_path / "tok.json"
    _build_tiny_tokenizer(str(tok_path))

    dpo_path = tmp_path / "dpo.jsonl"
    with open(dpo_path, "w") as f:
        for _ in range(20):
            for r in REACT_PAIRS:
                f.write(json.dumps(r) + "\n")

    train_records, val_records = load_dpo_records(
        dpo_path=str(dpo_path),
        tokenizer_path=str(tok_path),
        val_fraction=0.1,
        seed=42,
        context_length=128,
    )

    cfg = DPOConfig(
        vocab_size=512, context_length=128, embed_dim=64, n_layers=4,
        n_heads=2, ffn_dim=128, dropout=0.0,
        batch_size=4, grad_accum_steps=1,
        learning_rate=1e-3, min_learning_rate=1e-4,
        warmup_steps=5,
    )
    policy = Transformer(cfg)
    policy.apply(policy._init_weights)
    reference = copy.deepcopy(policy)
    for p in reference.parameters():
        p.requires_grad = False
    reference.eval()
    optimizer = build_optimizer(
        policy, cfg.learning_rate, cfg.weight_decay, (cfg.beta1, cfg.beta2),
    )
    tok = Tokenizer.from_file(str(tok_path))
    pad_id = tok.token_to_id("<pad>")

    initial_loss, initial_margin, initial_acc = evaluate_dpo(
        policy, reference, val_records, cfg, pad_id, "cpu", eval_iters=5,
    )

    n_steps = 60
    for step in range(n_steps):
        lr = cosine_lr_with_warmup(
            step, cfg.learning_rate, cfg.min_learning_rate,
            cfg.warmup_steps, n_steps,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr
        do_dpo_train_step(
            policy, reference, optimizer, cfg,
            train_records, pad_id, device="cpu",
        )

    final_loss, final_margin, final_acc = evaluate_dpo(
        policy, reference, val_records, cfg, pad_id, "cpu", eval_iters=5,
    )
    print(f"smoke initial: loss={initial_loss:.4f} margin={initial_margin:+.4f} acc={initial_acc:.2f}")
    print(f"smoke final:   loss={final_loss:.4f} margin={final_margin:+.4f} acc={final_acc:.2f}")
    assert final_margin > initial_margin + 0.5, (
        f"margin did not grow: {initial_margin} -> {final_margin}"
    )
