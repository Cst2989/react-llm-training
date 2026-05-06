# DESIGN_2: Pretraining

## Goal

Train the base transformer on `data/prose.jsonl` until it produces coherent React-flavored English. Output is `checkpoints/base.pt` — a model that can complete prompts but cannot yet answer questions in any specific format.

This is the longest stage. Expect 18–30 hours on an M-series Mac. The article spends the most time here because this is where most of the LLM "knowledge" is formed.

## Architecture (model.py)

A decoder-only transformer following the modern small-LLM stack. Every choice here matches what production small models (Llama 3, Mistral, Qwen) do.

### Block structure

Each transformer block, in order:

1. RMSNorm
2. Multi-head self-attention with RoPE on Q and K
3. Residual add
4. RMSNorm
5. SiLU-gated FFN (SwiGLU variant)
6. Residual add

This is pre-norm, not post-norm. Post-norm is more numerically unstable for deep stacks. The original transformer paper used post-norm; everyone has switched.

### Attention

Standard scaled dot-product attention with a causal mask. Heads are independent (no grouped-query or multi-query attention — those are optimizations for inference at much larger scale; pointless here and they complicate the code).

RoPE (Rotary Position Embeddings) applied to Q and K before the dot product. RoPE rotates each pair of dimensions by an angle that depends on the position; this encodes relative position into the dot product itself rather than adding a positional vector to the input.

The base frequency for RoPE: 10000.0 (the original RoPE paper default). At context length 256 this is fine; we don't need the extended-context tricks (NTK scaling, YaRN) that longer-context models use.

No attention dropout. Recent practice has moved away from dropout inside attention because it interacts badly with mixed precision and offers little regularization benefit at this scale. We do keep residual dropout (after the attention output, before the residual add) at 0.1 during pretraining only.

### FFN (SwiGLU)

Three linear layers, no biases:

- `gate_proj`: embed_dim → ffn_dim
- `up_proj`: embed_dim → ffn_dim
- `down_proj`: ffn_dim → embed_dim

Output: `down_proj(silu(gate_proj(x)) * up_proj(x))`

SwiGLU has been the standard FFN since Llama 1. It outperforms ReLU and GELU in every published comparison at small scale. The "gate_proj * up_proj" is element-wise multiplication.

`ffn_dim = 1024`, which is 4x the embed dim. SwiGLU papers sometimes use 2.67x to keep parameter counts equal, but at this scale the simplicity of 4x is worth it.

### Embeddings

Token embeddings only — no separate positional embeddings (RoPE handles that inside attention). Embedding matrix shape: `(8192, 256)`.

The output projection (the head that maps the final hidden state to vocabulary logits) shares weights with the input embedding. This is "tied embeddings" — same parameter matrix used twice. Saves ~2M parameters and is the standard choice.

### Initialization

- Linear weights: `nn.init.normal_(weight, mean=0.0, std=0.02)`
- Embedding weights: same as linear
- RMSNorm scale: `nn.init.ones_(weight)`
- No biases anywhere

This is the GPT-2 init scheme. There are fancier schemes (Llama uses depth-scaled init) but at 8 layers it doesn't matter.

## Data pipeline (data_utils.py)

### Encoding the corpus

At the start of training, read all of `data/prose.jsonl`, encode each `text` field with the tokenizer, prepend `<bos>` and append `<eos>`, then concatenate all tokens into one giant 1D tensor. Save this tensor to disk as `data/prose_tokens.pt` so re-runs skip encoding.

Concatenation matters. Pretraining doesn't treat each paragraph as a separate sequence. It treats the entire corpus as one stream and takes random windows from it. This is how every LLM is pretrained.

Expected total token count: roughly 10–15M tokens. (40MB of text, ~4 bytes per token average.)

### Sampling batches

Each training step samples `batch_size` random offsets into the token tensor. Each offset becomes a window of `context_length + 1` tokens. The first `context_length` tokens are the input; tokens shifted by one are the target.

```python
def get_batch(tokens, batch_size, context_length):
    # tokens: 1D tensor of all training tokens
    # Returns x: (batch_size, context_length), y: (batch_size, context_length)
    starts = torch.randint(0, len(tokens) - context_length - 1, (batch_size,))
    x = torch.stack([tokens[s : s + context_length] for s in starts])
    y = torch.stack([tokens[s + 1 : s + context_length + 1] for s in starts])
    return x, y
```

No epochs. We sample with replacement and run for a fixed number of steps. Epochs are a holdover from supervised learning; modern LLM pretraining uses step counts.

### Validation set

Hold out the last 5% of `prose.jsonl` (after the Stage 0 shuffle). Encode it the same way into `data/val_tokens.pt`. Used only for periodic loss evaluation, not for training.

## Hyperparameters

```python
@dataclass
class PretrainConfig:
    # Model dimensions (from README)
    vocab_size: int = 8192
    context_length: int = 256
    embed_dim: int = 256
    n_layers: int = 8
    n_heads: int = 8
    ffn_dim: int = 1024
    dropout: float = 0.1

    # Training
    batch_size: int = 32
    grad_accum_steps: int = 4   # Effective batch = 128
    max_steps: int = 50000
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95          # Lower than default 0.999; standard for LLMs

    # Logging / checkpointing
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 10
    save_interval: int = 2000
```

### Why these numbers

**Effective batch size 128.** Smaller batches train less efficiently per step. We use gradient accumulation (4 micro-batches of 32) because 128 samples × 256 tokens × float32 doesn't fit easily on Mac GPU memory in one shot.

**Learning rate 3e-4.** The "Karpathy constant" — the rate that works for nearly every small transformer. Higher rates diverge with float32 on small batches; lower rates train too slowly.

**Cosine schedule with warmup.** Linear warmup from 0 to 3e-4 over the first 1000 steps, then cosine decay to 3e-5 over the remaining 49000. Standard.

**Beta2 = 0.95.** Adam's default 0.999 is too smooth for LLM pretraining; gradients are more variable than in vision tasks. 0.95 is the GPT/Llama standard.

**Weight decay 0.1.** Decoupled (AdamW), applied to weight matrices but not to biases or RMSNorm scales. Same convention as every modern LLM.

**Grad clip 1.0.** Hard ceiling on global gradient norm. Without this, occasional large-loss batches send the model into NaN territory, especially on MPS.

**Max steps 50000.** Picked so total tokens seen ≈ 1.6B (50000 steps × 32 batch × 256 tokens × 4 accum = 1.6B). For ~10M params, this is roughly Chinchilla-optimal (Chinchilla suggests ~20× model size in tokens; we're well above that, which is fine for small models on narrow data).

## Training loop

```
for step in range(max_steps):
    optimizer.zero_grad()
    for accum_step in range(grad_accum_steps):
        x, y = get_batch(...)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        loss = loss / grad_accum_steps
        loss.backward()
    
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    
    update_lr_schedule()
    
    if step % log_interval == 0:
        print(f"step {step} loss {loss.item():.4f} grad_norm {grad_norm:.4f} lr {current_lr:.6f}")
    
    if step % eval_interval == 0:
        val_loss = evaluate(...)
        sample = generate_sample(...)  # See "Sampling during training" below
        print(f"step {step} val_loss {val_loss:.4f}")
        print(f"sample: {sample}")
    
    if step % save_interval == 0:
        save_checkpoint(...)
```

### Loss target

Cross-entropy in nats (PyTorch default). At step 0, loss should be ~9.0 (ln(8192) = 9.01 — uniform distribution over vocabulary). After warmup it drops fast; expect ~3.5 by step 1000. The model is producing coherent paragraphs around loss 1.8–2.2.

If loss plateaus above 3.0 after step 5000, something is wrong: bad data, broken tokenizer, or an architecture bug.

### Sampling during training

Every `eval_interval`, generate a 100-token completion from a fixed seed prompt:

```
"useEffect is a React hook that"
```

Print the output. This is the most reliable signal of whether training is actually working — the loss number is abstract, but reading the output tells you immediately whether the model has learned anything.

Early steps produce gibberish. Around step 5000, you should see real words. Around step 15000, recognizable React-flavored sentences. By step 30000+, coherent paragraphs.

## MPS-specific concerns

The MPS backend has known issues with transformer training past ~3000 steps — NaN/Inf values appear in attention or layer norm, weights corrupt, training diverges silently.

Defenses we build in:

**NaN watch.** After every backward pass, check `torch.isnan(loss) or torch.isinf(loss)`. If hit, log the step and try one recovery: roll back to last checkpoint, lower learning rate by 50%, continue. If it happens twice in a row, abort and recommend `--device cpu`.

**Periodic checkpointing.** Every 2000 steps, write a checkpoint. We tolerate losing 2000 steps of work to a crash. Keep the last 3 checkpoints rotating; older ones get deleted to save disk.

**float32 only.** No autocast, no bfloat16, no mixed precision. MPS bf16 support is incomplete and triggers the NaN issues faster. CPU doesn't have a working bf16 path either.

**Disable `torch.compile`.** Already documented in README, repeating because it's important: compile is broken on MPS, breaks gradient checkpointing, breaks dynamic shapes. Off everywhere.

## Checkpoint format

```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "step": step,
    "config": asdict(config),
    "tokenizer_path": "checkpoints/tokenizer.json",  # For traceability
    "best_val_loss": best_val_loss,
}
torch.save(checkpoint, "checkpoints/base.pt")
```

Save in two flavors:

- `checkpoints/base.pt` — most recent
- `checkpoints/base_best.pt` — lowest validation loss seen so far

Stage 3 loads `base_best.pt`, not `base.pt`. The most recent checkpoint isn't always the best one; loss curves can be noisy.

## Resumability

Top of the script: if `checkpoints/base.pt` exists and a `--resume` flag is set, load it and continue from `step + 1`. Otherwise start fresh. Optimizer state is in the checkpoint, so resuming preserves momentum buffers.

## Memory estimates

Rough numbers for an M-series Mac with 16GB unified memory:

- Model: ~10M params × 4 bytes = 40MB
- Optimizer state (AdamW = 2 buffers per param): 80MB
- Activations for batch 32 × ctx 256 × 8 layers: ~500MB peak
- Gradients: 40MB
- Token tensor (15M tokens × int64): 120MB
- **Total: ~800MB**

Comfortable on 16GB. On 8GB Macs, drop batch_size to 16 and grad_accum_steps to 8.

## What this stage produces

After this stage runs:

- `checkpoints/base.pt` — most recent checkpoint
- `checkpoints/base_best.pt` — best-validation checkpoint
- Stdout log (redirect to file for plotting): step, loss, val_loss, gradient norm, learning rate, sample completions

Stage 3 loads `base_best.pt` as its starting point.
