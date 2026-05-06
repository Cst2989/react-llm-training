# DESIGN_3: Supervised Fine-Tuning (SFT)

## Goal

Take the pretrained `base_best.pt` and continue training it on `data/sft.jsonl` so it learns to follow the Q&A format. Output: `checkpoints/sft.pt`.

After Stage 2 the model can produce React-flavored prose. After this stage, it can answer questions in the specific template:

```
Q: <question>
A: <answer>
```

## What changes vs. pretraining

The architecture, tokenizer, and shape of the model are identical. Same `model.py`, same forward pass, same loss function. Three things change:

1. **Different data.** Q&A pairs from `sft.jsonl` instead of prose stream.
2. **Masked loss.** We only compute loss on the answer tokens, not the question tokens.
3. **Smaller learning rate.** SFT uses ~1/10th the pretraining LR. We're nudging an already-trained model, not building one from scratch.

## Data preparation

### Loading

Read `data/sft.jsonl`. Each record is `{"prompt": "Q: ...\nA:", "response": " ..."}`.

For each record, tokenize prompt and response separately (no `<bos>` between them — we add `<bos>` once at the start of the combined sequence). Concatenate: `[<bos>, prompt_tokens, response_tokens, <eos>]`.

Build a parallel "loss mask" the same length as the token sequence: `0` for `<bos>` and prompt tokens, `1` for response tokens and `<eos>`. This mask is what makes SFT different from pretraining.

### Masked loss

During pretraining, every token contributed to the loss. During SFT, we only want the model to learn how to *generate answers*, not how to *generate questions*. The questions are inputs the model conditions on, not outputs it should produce.

```python
logits = model(input_ids)
loss = F.cross_entropy(
    logits.view(-1, vocab_size),
    target_ids.view(-1),
    reduction="none",
)
loss = (loss * loss_mask.view(-1)).sum() / loss_mask.sum()
```

The `reduction="none"` then masked average is the standard SFT loss. PyTorch's `ignore_index` parameter is an alternative if we set masked positions to `-100` in `target_ids`, which is cleaner and slightly faster. Either works.

### Padding and batching

SFT records vary in length. For batching, we pad to the longest sequence in each batch:

```python
max_len = max(len(seq) for seq in batch)
padded = [seq + [PAD_ID] * (max_len - len(seq)) for seq in batch]
```

Loss mask is also extended with zeros for padded positions, so padding never contributes to the loss.

For records longer than `context_length` (256), truncate the response side. Stage 0's quality control should keep this rare; if Stage 1's tokens-per-Q&A check showed any records over 256 tokens, the truncation logic must exist.

### Train/validation split

90/10 split, fixed seed. Validation set is held out, used only for evaluation. Same data discipline as pretraining.

## Hyperparameters

```python
@dataclass
class SFTConfig:
    # Inherited from base checkpoint, not configurable here
    # vocab_size, context_length, embed_dim, n_layers, n_heads, ffn_dim

    # Override these
    dropout: float = 0.0    # Off for SFT — we want the model to memorize the format

    # Training
    batch_size: int = 16    # Sequences are longer than pretraining windows; smaller batch
    grad_accum_steps: int = 8   # Effective batch = 128 (matches pretraining)
    epochs: int = 3
    learning_rate: float = 3e-5    # 10x smaller than pretraining
    min_learning_rate: float = 3e-6
    warmup_steps: int = 100
    weight_decay: float = 0.01     # Lower than pretraining
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    # Logging
    eval_interval: int = 200
    log_interval: int = 10
    save_interval: int = 500
```

### Why these numbers

**Epochs, not steps.** The SFT corpus is small (~8K records). Iterating over it 3 times is enough; more starts to overfit. Pretraining used step counts because the dataset is enormous and one epoch wouldn't fit in our compute budget; SFT can do real epochs.

**Learning rate 3e-5.** Standard SFT-after-pretraining ratio. Higher rates wreck the pretrained representations. Lower rates don't move the model far enough toward the desired format.

**Dropout 0.0.** During SFT we *want* the model to learn the exact template aggressively. Dropout works against this.

**No weight tying disable, no architecture changes.** Everything from pretraining stays.

## Loading the base checkpoint

```python
ckpt = torch.load("checkpoints/base_best.pt", map_location=device)
config = PretrainConfig(**ckpt["config"])
model = Transformer(config)
model.load_state_dict(ckpt["model_state_dict"])
# DO NOT load optimizer state — fresh optimizer with new LR
```

Optimizer is fresh. The pretraining optimizer's momentum is for a different loss landscape; reusing it would slow SFT down or cause oscillation.

## Training loop

Mostly identical to pretraining. Three changes:

1. Outer loop is `for epoch in range(epochs):` with a step counter incrementing across epochs.
2. Loss is masked (see above).
3. Sampling during eval uses a Q&A prompt, not a prose prompt:

```python
sample_prompts = [
    "Q: What is useEffect?\nA:",
    "Q: How do I prevent unnecessary re-renders?\nA:",
    "Q: When should I use useMemo?\nA:",
]
```

Print all three sample completions every eval. They give a fast read on whether the format is being learned.

## Loss target

SFT loss is hard to compare to pretraining loss because masking changes the denominator. Expect SFT to start around 2.5–3.5 (the pretrained model isn't familiar with the Q&A template) and drop to 1.0–1.5 by the end of epoch 3.

The qualitative signal matters more than the number. Within the first few hundred steps you should see sample completions that look like answers (start with a verb, 2–4 sentences, end with `<eos>`). If they don't, either the data is bad or the masking is wrong.

## Overfitting

SFT can overfit fast on a small dataset. Watch for:

- Training loss continuing to drop while validation loss rises
- Sample completions that look memorized (verbatim phrases from the training set)
- Loss going below 0.5 — at this scale that's almost always memorization

If overfitting hits before 3 epochs complete, stop early. Save the lowest-val-loss checkpoint as `sft_best.pt`.

## Edge case: question repetition

A common SFT failure: the model learns to copy the question into its answer ("Q: What is useEffect? A: useEffect is..."). Sometimes this is fine; sometimes it produces awkward repetitions.

The fix is at the data level (Stage 0's prompt asked for answers that "start with a verb or noun phrase", which discourages this). If it shows up anyway, document it and let DPO fix it.

## Checkpoint format

Same as Stage 2:

```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "step": step,
    "epoch": epoch,
    "config": asdict(config),
    "tokenizer_path": "checkpoints/tokenizer.json",
    "best_val_loss": best_val_loss,
}
```

Save `sft.pt` (most recent) and `sft_best.pt` (lowest val loss). Stage 4 loads `sft_best.pt`.

## What this stage produces

- `checkpoints/sft.pt` — most recent
- `checkpoints/sft_best.pt` — best validation loss
- Stdout log with loss curves and Q&A sample completions

The model now answers questions in the right format. Quality is unreliable — Stage 4 addresses that.
