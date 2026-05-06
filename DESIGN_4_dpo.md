# DESIGN_4: Direct Preference Optimization (DPO)

## Goal

Take `sft_best.pt` and train it on `data/dpo.jsonl` so it prefers good answers over bad ones. Output: `checkpoints/dpo.pt`.

After Stage 3 the model can answer questions but is unreliable — sometimes outdated, sometimes vague, sometimes wrong. DPO shifts probability mass toward "chosen" responses and away from "rejected" ones for the same prompt.

## Why DPO instead of RLHF

RLHF (Reinforcement Learning from Human Feedback) is the original technique used by ChatGPT. It requires:

1. Training a separate reward model on preference data
2. Running PPO (or similar RL) using that reward model as the optimization target
3. Carefully tuning to prevent the policy from gaming the reward model

DPO collapses all three into a single supervised loss with no reward model and no RL. It uses the (chosen, rejected) preference pairs directly. The math falls out of the same Bradley-Terry preference model RLHF uses, but rearranged so the policy itself implicitly defines the reward.

For our scale, DPO is the right choice. RLHF would be a separate week-long project on its own. DPO trains in 1–2 hours and produces equivalent results in published comparisons.

## How DPO works

### The setup

Two models in memory at once:

- **Policy model** — the model being trained, initialized from `sft_best.pt`. Updates during training.
- **Reference model** — a frozen copy of `sft_best.pt`. Never updates. Provides a baseline for "how likely is this response under the original SFT model."

The reference model exists to anchor the policy. Without it, the policy could push probabilities arbitrarily — DPO penalizes the policy from drifting too far from where it started.

### The loss

For each preference triple `(prompt, chosen, rejected)`:

1. Compute `logp_chosen_policy` — sum of log-probs of the chosen tokens under the policy model
2. Compute `logp_chosen_ref` — same under the reference model
3. Compute `logp_rejected_policy` — sum of log-probs of the rejected tokens under the policy model
4. Compute `logp_rejected_ref` — same under the reference model

The DPO loss is:

```python
chosen_logratio = logp_chosen_policy - logp_chosen_ref
rejected_logratio = logp_rejected_policy - logp_rejected_ref
loss = -F.logsigmoid(beta * (chosen_logratio - rejected_logratio)).mean()
```

This loss minimizes when the policy assigns higher probability to chosen than rejected, *relative to the reference*. It's a margin loss in log-probability space.

`beta` is the regularization strength — how aggressively the policy can drift from the reference. Standard value: `0.1`. Higher beta keeps the policy closer to SFT; lower beta lets it diverge more.

### Important detail: log-probs are summed over response tokens only

Same masking principle as SFT. Compute the log-prob of each response token, sum them. The prompt tokens don't contribute. The reference and policy must use the same mask, otherwise the comparison is meaningless.

```python
def get_response_logprobs(model, input_ids, response_mask):
    # input_ids: (B, T)
    # response_mask: (B, T) with 1.0 on response tokens
    logits = model(input_ids)
    # Shift for next-token prediction
    logits = logits[:, :-1, :]
    targets = input_ids[:, 1:]
    response_mask = response_mask[:, 1:]
    
    log_probs = F.log_softmax(logits, dim=-1)
    token_logprobs = log_probs.gather(2, targets.unsqueeze(-1)).squeeze(-1)
    return (token_logprobs * response_mask).sum(dim=-1)
```

Returns one number per sequence — the sum of log-probs for the response tokens.

## Data preparation

### Loading

Read `data/dpo.jsonl`. Each record has `prompt`, `chosen`, `rejected`.

For each record, build TWO sequences:

- `chosen_seq = [<bos>, prompt_tokens, chosen_tokens, <eos>]`
- `rejected_seq = [<bos>, prompt_tokens, rejected_tokens, <eos>]`

Plus matching response masks for each.

### Batching

Each batch is `batch_size` preference pairs. For each pair we run *two* forward passes per model (chosen and rejected), so the effective compute per step is 4x SFT (2 sequences × 2 models).

Pad chosen and rejected separately within each batch (they may have different lengths).

### Train/validation split

90/10, fixed seed. Same as SFT.

## Hyperparameters

```python
@dataclass
class DPOConfig:
    # Inherited from SFT checkpoint
    # (model dimensions stay the same)

    dropout: float = 0.0

    # DPO-specific
    beta: float = 0.1   # KL regularization coefficient

    # Training
    batch_size: int = 8     # Smaller because each step is 4x compute
    grad_accum_steps: int = 16    # Effective batch = 128
    epochs: int = 1
    learning_rate: float = 5e-6   # Even smaller than SFT
    min_learning_rate: float = 5e-7
    warmup_steps: int = 50
    weight_decay: float = 0.0     # Off — DPO is short, regularization comes from reference
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    eval_interval: int = 100
    log_interval: int = 10
    save_interval: int = 200
```

### Why these numbers

**Single epoch.** DPO is short. The point isn't to memorize preferences; it's to nudge the policy in the right direction. More than one epoch usually causes the model to degrade — too aggressive a push away from the reference distribution.

**LR 5e-6.** Roughly 1/6th the SFT rate. DPO is unstable at higher rates; the loss has a sigmoid in it that can saturate.

**Beta 0.1.** The DPO paper's default. Higher (0.5+) and the policy barely moves. Lower (0.01) and the policy can collapse — produce degenerate output that scores high on the loss but generates garbage.

**Weight decay 0.0.** The reference model is the regularizer in DPO. AdamW weight decay would double-regularize and slow convergence.

## Memory considerations

Two models in memory means roughly double the parameter count to track: 20M params at float32 = 80MB, plus optimizer state on the policy only. Activations are 4x SFT because we run forward four times per step (chosen-policy, chosen-ref, rejected-policy, rejected-ref).

To save memory:

- Reference model is in `eval()` mode, gradients disabled (`torch.no_grad()` around its forward passes).
- Reference model loaded once; its log-probs for each batch are computed in a no-grad block.
- Use `torch.set_grad_enabled(False)` around reference forward.

The reference forward passes don't allocate gradient buffers, so the actual memory hit is closer to 1.3x SFT, not 2x.

## Training loop

```
for step in range(total_steps):
    optimizer.zero_grad()
    for accum in range(grad_accum_steps):
        batch = sample_batch()
        
        # Reference: no grad
        with torch.no_grad():
            ref_logp_chosen = get_response_logprobs(ref_model, batch.chosen_ids, batch.chosen_mask)
            ref_logp_rejected = get_response_logprobs(ref_model, batch.rejected_ids, batch.rejected_mask)
        
        # Policy: with grad
        pol_logp_chosen = get_response_logprobs(policy_model, batch.chosen_ids, batch.chosen_mask)
        pol_logp_rejected = get_response_logprobs(policy_model, batch.rejected_ids, batch.rejected_mask)
        
        chosen_logratio = pol_logp_chosen - ref_logp_chosen
        rejected_logratio = pol_logp_rejected - ref_logp_rejected
        
        loss = -F.logsigmoid(beta * (chosen_logratio - rejected_logratio)).mean()
        loss = loss / grad_accum_steps
        loss.backward()
    
    grad_norm = clip_grad_norm_(policy_model.parameters(), grad_clip)
    optimizer.step()
    update_lr()
    
    if step % log_interval == 0:
        # Print loss, plus diagnostics:
        # - average chosen_logratio (positive = good, negative = problem)
        # - average rejected_logratio (negative = good)
        # - average margin = chosen_logratio - rejected_logratio
        print(...)
```

## Diagnostics

Plain loss is hard to read in DPO. The interpretable quantities are:

**Chosen logratio.** `logp_chosen_policy - logp_chosen_ref`. Should trend positive — policy assigns higher prob to chosen than reference does. If it's negative, the model is moving away from chosen, which is wrong.

**Rejected logratio.** `logp_rejected_policy - logp_rejected_ref`. Should trend negative — policy assigns lower prob to rejected than reference. If it's positive, DPO is failing.

**Margin.** Chosen logratio minus rejected logratio. Should grow over training. This is what the loss directly maximizes.

**Reward accuracy.** Fraction of the batch where margin > 0. Should climb from ~50% (random) toward 80%+. If it doesn't reach 70% by mid-training, beta is probably too high or LR too low.

Print all four at every `log_interval`.

## Sampling during training

Same Q&A prompts as SFT. Compare outputs side-by-side with the SFT model's outputs to see whether DPO is improving them.

The improvement is usually subtle:

- Fewer mentions of class components and legacy lifecycle methods
- More direct answers (less "it depends" hedging)
- Better adherence to the answer style trained into the chosen examples

## Failure modes

**Reward hacking / collapse.** If beta is too low or LR too high, the policy finds shortcuts that win the DPO loss without producing better outputs. Symptoms: margin grows huge but generated text becomes garbage. Watch sample outputs; if they degrade while loss looks good, lower LR or raise beta.

**No movement.** Margin stays near zero, loss stays near `-log(0.5) = 0.693`. The reference and policy diverge slowly. Either beta is too high, the data is too easy, or the SFT model is already good. If sample outputs look fine, this is acceptable.

**NaN in log-sigmoid.** If the margin gets huge in either direction, `logsigmoid` underflows. PyTorch's implementation handles this correctly; if NaN appears, the cause is upstream (NaN in logits, usually from MPS).

## Checkpoint format

Same as Stage 3. Save `dpo.pt` (most recent) and `dpo_best.pt` (lowest val loss).

```python
checkpoint = {
    "model_state_dict": policy_model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "step": step,
    "config": asdict(config),
    "tokenizer_path": "checkpoints/tokenizer.json",
    "reference_checkpoint": "checkpoints/sft_best.pt",
    "best_val_loss": best_val_loss,
}
```

The `reference_checkpoint` field documents which model was the reference. Useful when re-running.

## What this stage produces

- `checkpoints/dpo.pt` — most recent
- `checkpoints/dpo_best.pt` — best validation loss
- Stdout log with loss, margin, reward accuracy, sample comparisons

This is the final trained model. Stage 5 loads `dpo_best.pt` for inference.
