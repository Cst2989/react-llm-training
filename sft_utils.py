"""Stage 3 utilities: masked loss, train step, evaluate, Q&A sampling,
checkpoint I/O. Reuses pretrain_utils where it can.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pretrain_utils import generate as _generate
from sft_data import get_sft_batch


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy averaged over positions where mask == 1.

    logits:  (B, T, V)
    targets: (B, T) int64
    mask:    (B, T) int64 (or bool)

    Padding and prompt tokens (mask == 0) don't contribute. If the entire
    mask is zero, returns 0 to avoid divide-by-zero.
    """
    B, T, V = logits.shape
    per_token = F.cross_entropy(
        logits.view(-1, V),
        targets.view(-1),
        reduction="none",
    )
    flat_mask = mask.view(-1).to(per_token.dtype)
    denom = flat_mask.sum()
    if denom.item() == 0:
        return torch.tensor(0.0, device=logits.device)
    return (per_token * flat_mask).sum() / denom


def do_sft_train_step(
    model,
    optimizer,
    cfg,
    records: list,
    pad_id: int,
    device: str,
    batches_override=None,
) -> tuple[float, float]:
    """One optimizer step with gradient accumulation and clipping.

    `records` is the full list of encoded SFT records to sample from.
    `batches_override`: for tests, a pre-built (x, y, mask) tuple to use
    instead of sampling. When set, grad_accum_steps is forced to 1.

    Returns (loss_value, grad_norm).
    """
    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    n_accum = 1 if batches_override is not None else cfg.grad_accum_steps

    for _ in range(n_accum):
        if batches_override is not None:
            x, y, mask = batches_override
        else:
            x, y, mask = get_sft_batch(records, cfg.batch_size, pad_id, device)
        logits = model(x)
        loss = masked_cross_entropy(logits, y, mask)
        accum_loss += loss.item()
        (loss / n_accum).backward()

    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return accum_loss / n_accum, grad_norm.item()


@torch.no_grad()
def evaluate_sft(
    model,
    val_records: list,
    cfg,
    pad_id: int,
    device: str,
    eval_iters: int = 20,
) -> float:
    """Mean masked cross-entropy across `eval_iters` random val batches."""
    model.eval()
    losses: list[float] = []
    for _ in range(eval_iters):
        x, y, mask = get_sft_batch(val_records, cfg.batch_size, pad_id, device)
        logits = model(x)
        losses.append(masked_cross_entropy(logits, y, mask).item())
    return float(sum(losses) / len(losses))


SAMPLE_QA_PROMPTS = [
    "Q: What is useEffect?\nA:",
    "Q: How do I prevent unnecessary re-renders?\nA:",
    "Q: When should I use useMemo?\nA:",
]


@torch.no_grad()
def sample_qa_completions(
    model,
    tokenizer,
    cfg,
    device: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int = 40,
) -> list[tuple[str, str]]:
    """Run all three Q&A prompts through the model and return
    (prompt, decoded_completion) pairs. Decoding includes the prompt
    plus the new tokens, so the caller can print the whole conversation
    or strip the prompt prefix if it prefers."""
    model.eval()
    bos_id = tokenizer.token_to_id("<bos>")
    out: list[tuple[str, str]] = []
    for prompt in SAMPLE_QA_PROMPTS:
        prompt_ids = tokenizer.encode(prompt).ids
        input_ids = torch.tensor(
            [bos_id] + prompt_ids, dtype=torch.int64,
        ).unsqueeze(0).to(device)
        full_ids = _generate(
            model, input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
        decoded = tokenizer.decode(full_ids[0].tolist())
        out.append((prompt, decoded))
    return out


def save_sft_checkpoint(
    model,
    optimizer,
    step: int,
    epoch: int,
    cfg,
    best_val_loss: float,
    path: str,
    tokenizer_path: str,
) -> None:
    """Write SFT checkpoint dict (matches Stage 2 format + epoch field)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "epoch": epoch,
            "config": asdict(cfg),
            "tokenizer_path": tokenizer_path,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_sft_checkpoint(
    path: str,
    model,
    optimizer,
) -> tuple[int, int, float]:
    """Restore model + optimizer from SFT checkpoint.
    Returns (step, epoch, best_val_loss)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["step"], ckpt["epoch"], ckpt["best_val_loss"]


def load_base_for_sft(path: str, model) -> None:
    """Load model weights only from a Stage 2 checkpoint. The pretraining
    optimizer state is intentionally NOT loaded (SFT uses a fresh
    optimizer at a different LR)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
