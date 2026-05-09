"""Stage 4 utilities: response log-prob extraction, DPO loss, train step,
evaluate, checkpoint I/O.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dpo_data import get_dpo_batch


def get_response_logprobs(
    model,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Sum of log-probs of response tokens under the model.

    input_ids:     (B, T) int64 - full sequence including <bos>, prompt, response, <eos>
    response_mask: (B, T) int or float - 1 over response + <eos>, 0 elsewhere

    Returns: (B,) float tensor where each entry is the sum of log P(token_t)
    for all response positions in that row.

    The standard next-token-prediction shift is applied internally:
        logits[..., t, :] predicts input_ids[..., t+1]
    """
    logits = model(input_ids)
    # Shift to align: logits[:, :-1, :] predicts input_ids[:, 1:]
    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    mask = response_mask[:, 1:].to(logits.dtype)

    log_probs = F.log_softmax(logits, dim=-1)
    # Pick the log-prob of the actual target token at each position
    token_logprobs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logprobs * mask).sum(dim=-1)


def dpo_loss(
    policy_chosen_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, dict]:
    """Compute the DPO loss and a few diagnostic quantities.

    All inputs are (B,) tensors of summed response log-probs.

    Returns (loss, diag) where diag contains:
      - chosen_logratio   = policy_chosen_logp - ref_chosen_logp        (should trend +)
      - rejected_logratio = policy_rejected_logp - ref_rejected_logp    (should trend -)
      - margin            = chosen_logratio - rejected_logratio         (should grow)
      - reward_accuracy   = fraction of batch where margin > 0          (should climb)
    """
    chosen_logratio = policy_chosen_logp - ref_chosen_logp
    rejected_logratio = policy_rejected_logp - ref_rejected_logp
    margin = chosen_logratio - rejected_logratio
    loss = -F.logsigmoid(beta * margin).mean()
    diag = {
        "chosen_logratio": chosen_logratio.detach(),
        "rejected_logratio": rejected_logratio.detach(),
        "margin": margin.detach(),
        "reward_accuracy": (margin > 0).float().mean().detach(),
    }
    return loss, diag


def do_dpo_train_step(
    policy_model,
    reference_model,
    optimizer,
    cfg,
    records: list,
    pad_id: int,
    device: str,
    batches_override=None,
) -> tuple[float, dict]:
    """One DPO step with gradient accumulation. Reference is in eval mode
    with grad disabled.

    `batches_override`: for tests, a (c_ids, c_mask, r_ids, r_mask) tuple
    used in place of sampling; n_accum forced to 1.

    Returns (avg_loss, last_diag) where last_diag is the diagnostic dict
    from the final micro-batch (the others are averaged into accum_loss).
    """
    policy_model.train()
    reference_model.eval()
    optimizer.zero_grad()

    accum_loss = 0.0
    last_diag = None
    n_accum = 1 if batches_override is not None else cfg.grad_accum_steps

    for _ in range(n_accum):
        if batches_override is not None:
            c_ids, c_mask, r_ids, r_mask = batches_override
        else:
            c_ids, c_mask, r_ids, r_mask = get_dpo_batch(
                records, cfg.batch_size, pad_id, device,
            )

        with torch.no_grad():
            ref_chosen = get_response_logprobs(reference_model, c_ids, c_mask)
            ref_rejected = get_response_logprobs(reference_model, r_ids, r_mask)

        pol_chosen = get_response_logprobs(policy_model, c_ids, c_mask)
        pol_rejected = get_response_logprobs(policy_model, r_ids, r_mask)

        loss, diag = dpo_loss(
            pol_chosen, ref_chosen, pol_rejected, ref_rejected, beta=cfg.dpo_beta,
        )
        accum_loss += loss.item()
        last_diag = diag
        (loss / n_accum).backward()

    grad_norm = nn.utils.clip_grad_norm_(policy_model.parameters(), cfg.grad_clip)
    optimizer.step()
    return accum_loss / n_accum, {**last_diag, "grad_norm": grad_norm.detach()}


@torch.no_grad()
def evaluate_dpo(
    policy_model,
    reference_model,
    val_records: list,
    cfg,
    pad_id: int,
    device: str,
    eval_iters: int = 20,
) -> tuple[float, float, float]:
    """Mean (loss, margin, reward_accuracy) over `eval_iters` random val batches."""
    policy_model.eval()
    reference_model.eval()
    losses: list[float] = []
    margins: list[float] = []
    accs: list[float] = []
    for _ in range(eval_iters):
        c_ids, c_mask, r_ids, r_mask = get_dpo_batch(
            val_records, cfg.batch_size, pad_id, device,
        )
        ref_c = get_response_logprobs(reference_model, c_ids, c_mask)
        ref_r = get_response_logprobs(reference_model, r_ids, r_mask)
        pol_c = get_response_logprobs(policy_model, c_ids, c_mask)
        pol_r = get_response_logprobs(policy_model, r_ids, r_mask)
        loss, diag = dpo_loss(pol_c, ref_c, pol_r, ref_r, beta=cfg.dpo_beta)
        losses.append(loss.item())
        margins.append(diag["margin"].mean().item())
        accs.append(diag["reward_accuracy"].item())
    return (
        float(sum(losses) / len(losses)),
        float(sum(margins) / len(margins)),
        float(sum(accs) / len(accs)),
    )


def save_dpo_checkpoint(
    policy_model,
    optimizer,
    step: int,
    cfg,
    best_val_loss: float,
    path: str,
    tokenizer_path: str,
    reference_checkpoint: str,
) -> None:
    """Write DPO checkpoint dict."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "config": asdict(cfg),
            "tokenizer_path": tokenizer_path,
            "reference_checkpoint": reference_checkpoint,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_dpo_checkpoint(
    path: str,
    policy_model,
    optimizer,
) -> tuple[int, float]:
    """Restore policy + optimizer from a DPO checkpoint.
    Returns (step, best_val_loss)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    policy_model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["step"], ckpt["best_val_loss"]


def load_sft_for_dpo(
    path: str,
    policy_model,
    reference_model,
) -> None:
    """Load SFT model weights into BOTH the policy and the reference, then
    freeze the reference (no gradients)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    policy_model.load_state_dict(state)
    reference_model.load_state_dict(state)
    for p in reference_model.parameters():
        p.requires_grad = False
    reference_model.eval()
