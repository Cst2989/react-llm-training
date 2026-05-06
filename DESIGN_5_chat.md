# DESIGN_5: Inference and chat

## Goal

A `5_chat.py` script that loads `dpo_best.pt` and lets you ask it React questions. Plus the inference utilities needed by earlier stages for their sampling-during-training output.

This is the smallest stage by code volume, but it's where the model becomes interactive. The article uses this script's output for its end-to-end demo.

## Two inference paths

The code splits into two entry points sharing the same generation core:

**Interactive chat (`5_chat.py`).** A REPL. User types a question, the model answers, repeat. Uses KV cache for speed. Streams tokens to the terminal as they're generated.

**Programmatic generation (`generate()` function in `data_utils.py` or `model.py`).** Called by Stages 2, 3, and 4 during training to produce sample completions. Doesn't need to be fast; doesn't need streaming. Just `(prompt, max_tokens) -> completion`.

Both share the same sampling logic. The difference is wrapping.

## The sampling function

```python
@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=200,
             temperature=0.8, top_k=40, top_p=0.9, eos_id=None):
    model.eval()
    input_ids = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([input_ids], device=device)
    
    for _ in range(max_new_tokens):
        # Truncate to context_length if needed
        ids_to_use = input_ids[:, -context_length:]
        logits = model(ids_to_use)[:, -1, :]  # Last token's logits
        
        next_id = sample_token(logits, temperature, top_k, top_p)
        input_ids = torch.cat([input_ids, next_id], dim=1)
        
        if eos_id is not None and next_id.item() == eos_id:
            break
    
    return tokenizer.decode(input_ids[0].tolist())
```

`sample_token` applies temperature scaling, top-k truncation, and top-p (nucleus) sampling, then samples one ID from the resulting distribution. Standard implementation; nothing model-specific.

## KV cache

Naive generation re-runs the full transformer on the entire growing sequence at every step. At step 100 we re-process the first 100 tokens that haven't changed. Quadratic work for a linear problem.

The KV cache fixes this. Inside each attention block, K and V matrices for previous tokens are saved. When a new token arrives, we compute K and V for *just that token*, append them to the cache, and run attention with Q from the new token against the full cached K and V.

Implementation lives in `model.py`. Each attention layer accepts an optional `past_kv` argument and returns the updated cache:

```python
def forward(self, x, past_kv=None):
    q = self.q_proj(x)
    k = self.k_proj(x)
    v = self.v_proj(x)
    
    if past_kv is not None:
        past_k, past_v = past_kv
        k = torch.cat([past_k, k], dim=1)
        v = torch.cat([past_v, v], dim=1)
    
    # ... attention math ...
    
    return output, (k, v)
```

The top-level `Transformer.forward` accepts a list of past_kv (one per layer) and returns the updated list. The chat loop maintains this list across tokens.

When the cache grows past `context_length`, drop oldest entries (sliding window) — this matches what training saw. The model has not been trained to handle longer context; sliding is the safe option.

For training-time sample generation (Stages 2, 3, 4), the KV cache is optional. Sampling 100 tokens from a 256-context model is fast enough without it. Skip the cache there to keep training-loop code simple. The chat REPL uses the cache because terminal latency matters.

## Chat REPL

```python
def main():
    model, tokenizer, config = load_checkpoint("checkpoints/dpo_best.pt")
    
    print("React-tiny-LLM ready. Type a question, or 'exit' to quit.\n")
    
    while True:
        question = input("Q: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        
        prompt = f"Q: {question}\nA:"
        print("A:", end="", flush=True)
        
        for token_str in stream_generate(model, tokenizer, prompt, ...):
            print(token_str, end="", flush=True)
        print("\n")
```

`stream_generate` is a generator that yields each new token's decoded string as it's produced. The loop prints them with `flush=True` so they appear immediately.

Streaming detail: tokens decoded individually can produce broken UTF-8 (a multi-byte character split across two tokens). Keep a small byte buffer; only print when it's valid UTF-8.

## Default sampling parameters

```python
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_K = 40
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_NEW_TOKENS = 200
```

Lower temperature than the article's earlier draft suggested (0.7 vs 0.8) because at 10M scale, higher temperatures cause the model to lose coherence quickly. 0.7 keeps it on-topic without being deterministic.

Expose these as command-line flags on `5_chat.py`:

```
python 5_chat.py --temperature 0.5 --top-k 20
```

Useful for the article — we can show the same prompt at different temperatures and discuss how sampling shapes the output.

## Stop conditions

Generation stops when any of:

1. `<eos>` token is sampled
2. `max_new_tokens` reached
3. Context length exceeded (after sliding window)
4. The user hits Ctrl+C (REPL only — wrap the generation loop in a try/except KeyboardInterrupt)

For the REPL, also stop on a double newline. The model is trained on Q&A format and will sometimes generate `\nQ: ` to start a new question; we cut it off there.

## Loading checkpoints

```python
def load_checkpoint(path):
    ckpt = torch.load(path, map_location=device)
    config = PretrainConfig(**ckpt["config"])  # All checkpoints save the pretrain config
    model = Transformer(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    
    tokenizer_path = ckpt.get("tokenizer_path", "checkpoints/tokenizer.json")
    tokenizer = Tokenizer.from_file(tokenizer_path)
    
    return model, tokenizer, config
```

Same pattern in every stage that needs a model. Centralize this in `data_utils.py` so all five scripts use one implementation.

The script accepts `--checkpoint <path>` so you can chat with `base_best.pt`, `sft_best.pt`, or `dpo_best.pt` to compare. The article uses this to show side-by-side outputs from the three checkpoints on the same prompt.

## What "good output" looks like

Calibrate expectations. After all training, on a question like "How do I prevent unnecessary re-renders?", you might get something like:

> Use React.memo to wrap the component. React.memo skips re-rendering when the props have not changed. For function props, also use useCallback to keep the same identity between renders.

Or you might get something like:

> Use useMemo to memoize the component. This prevents the component from being recreated on every render.

The first answer is correct. The second is wrong (useMemo doesn't memoize components). Both are grammatical, both follow the format, both look plausible. This is the ceiling for 10M parameters: it learns the *shape* of correct answers without reliably learning the *truth* of them.

The article should be honest about this. The point isn't a useful model. The point is that every stage of how real LLMs are built ran on a laptop and produced output you can read.

## What this stage produces

- `5_chat.py` — runnable script for the REPL
- A `generate()` function in `data_utils.py` used by Stages 2, 3, 4 during training
- KV cache support inside `model.py`'s attention layer

No new data files, no checkpoints. This is the consumer of everything the previous stages built.
