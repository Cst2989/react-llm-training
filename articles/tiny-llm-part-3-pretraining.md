---
title: "Building a tiny LLM, part 3: pretraining the transformer"
excerpt: "How a 10M-parameter network learns React grammar from 5.5M tokens, in ~250 lines of PyTorch and 24 hours of laptop runtime."
publishDate: 2026-05-08
image: '~/assets/images/articles/tiny-llm-pretrain.png'
category: 'Machine Learning'
readTime: '8 min read'
tags: ['LLM', 'Machine Learning', 'Transformer', 'Pretraining', 'PyTorch']
---

At the end of part 2 we had `tokenizer.json` and 25MB of `prose.jsonl`. Combined, they're a long sequence of integers — about 5.5 million of them.

The model that's going to learn React from those integers doesn't exist yet.

Pretraining is where we build that model and teach it to predict the next integer in the sequence, 50,000 batches at a time, for the next 18 to 30 hours of laptop runtime.

This is part 3 of a 5-part series. We write a 10M-parameter transformer in PyTorch, set up the training loop, run a smoke test to prove it works, and end with an artifact called `checkpoints/base_best.pt` — the weights every later stage starts from.

This stage has multiple parts:

- **A small transformer** written from scratch in ~250 lines of PyTorch.

- **A data feeder** that turns `prose.jsonl` into random 256-token windows.

- **A training loop** with optimizer, learning-rate schedule, and gradient clipping.

- **A NaN watchdog** because Apple Silicon will sometimes return a lot of NaN.

- **A smoke test** that proves the pipeline works in 5 seconds.

## What we're building

The model is a small **decoder-only transformer** — same family as GPT, Llama, Claude, but a thousand times smaller. It has about 10 million parameters in total.

For scale: Llama 3 starts at 8 billion parameters (800x bigger than ours) and goes up to 405 billion. Claude Sonnet 4.6 isn't published but is widely estimated in the hundreds of billions (Anthropic doesn't disclose exact specs). 

Our 10M-param model is closer to a smart autocomplete than to anything you'd hold a conversation with — and that's the point. We trade quality for being able to train the whole thing in a day on a laptop.

A decoder-only transformer takes a sequence of token IDs and, for each position in the sequence, returns a probability distribution over the vocabulary for what the NEXT token should be. Give it `[the, cat, sat, on, the]`, transformed into indexes, it will return the next probable index, transform it to string and it tells you `mat` is more likely than `airplane`.

That's the whole job during pretraining: predict the next integer given the integers before it, 50,000 batches in a row, until the model gets good at it.

The shape of what we're building:

The model is mostly a stack of identical building blocks called **transformer blocks**. Each block takes a sequence of token vectors and refines them — every token gets to look at the tokens around it and update its own vector based on what the others say. 

We stack 8 of these — token IDs go in the bottom, and vocabulary probabilities come out the top.

What we will have:

- **8 transformer blocks stacked.**
- **~10 million total parameters.** Mostly inside the 8 blocks.
- **256-token context window.** The model can look at most 256 tokens back when predicting the next one.

We don't invent the architecture. Every choice is borrowed from modern small open-source LLMs (Llama 3, Mistral, Qwen):

- **RMSNorm** for normalization layers. Keeps numbers in a sane range during training so things don't explode at depth.
- **RoPE** for position encoding. Tells the model where each token sits in the sequence.
- **SwiGLU** for the feed-forward layer inside each block. A modern variant that consistently beats older choices at small scale.
- **Tied input/output embeddings.** The table that maps token IDs to vectors at the bottom of the model is the same table that maps vectors back to token IDs at the top. Saves 2 million parameters.

If those names mean nothing to you, that's fine. Think of them as the equivalent of "we use TanStack Query instead of writing fetch by hand" — they're well-known building blocks the field has settled on.

## The data feeder

Pretraining doesn't load `prose.jsonl` directly. The disk format is line-by-line JSON, and what the model needs is a tensor of token IDs.

A **tensor** is PyTorch's name for a multi-dimensional array — basically a JavaScript array that can run on the GPU. A 1D tensor is a flat list of numbers like `[5, 12, 47, ...]`; a 2D tensor is a grid; higher dimensions stack from there. The whole pretraining pipeline is tensors flowing through the model.

So the first thing the training script does on startup is encode every paragraph in `prose.jsonl` to integers, wrap each one with `<bos>` and `<eos>` markers (we explained what these markers are in previous article), and concatenate the whole dataset into one long ~5.5M-element tensor. Saved to `data/prose_tokens.pt`.

We split the dataset 95/5. The last 5% of paragraphs become the validation set, saved separately as `data/val_tokens.pt`. The split is deterministic — same paragraphs every run — so eval numbers are comparable across restarts.

The training loop doesn't read the tensor sequentially. It samples random 256-token windows:

```python
def get_batch(tokens, batch_size, context_length, device):
    n = len(tokens)
    starts = torch.randint(0, n - context_length - 1, (batch_size,))
    x = torch.stack([tokens[s : s + context_length] for s in starts])
    y = torch.stack([tokens[s + 1 : s + context_length + 1] for s in starts])
    return x.to(device), y.to(device)
```

`x` is the input window. `y` is the same window shifted by one position — the targets the model has to predict. 

At every position in `x`, the corresponding position in `y` is the token that actually came next in the dataset.

Random windows have an underrated property: they're stateless. There's no "epoch" to track, no re-shuffling between passes. 

The script samples 32 windows per call, every call, until it hits `max_steps`.

## The training loop

One training step does what every PyTorch tutorial does:

1. **Sample a batch of windows.** Pull 32 random 256-token windows from the training tensor — that's the `get_batch` function from the section above. Each window is one training example, with `x` being the input and `y` being the next-token targets.

2. **Run the model forward.** Feed those windows through the 8 transformer blocks. The model outputs, for every position in every window, a probability distribution over all 8,192 vocabulary tokens — its best guess for what comes next at that position. The output shape is `(32, 256, 8192)`: 32 windows × 256 positions × 8,192 probabilities at each position.

3. **Compute the loss.** Compare the model's predictions to the actual next tokens in `y`. The loss is a single number that measures how wrong the predictions are across the whole batch — high when the model is confidently wrong, low when it's predicting the right token. We use **cross-entropy**, the standard loss for "pick one of N options" problems.

4. **Run `.backward()` to get gradients.** PyTorch traces every operation that produced the loss and computes, for each of the model's 10 million parameters, "if I nudged this parameter slightly, would the loss go up or down, and by how much?" That direction-and-magnitude per parameter is the gradient. This is the part that makes deep-learning frameworks special — you don't compute these derivatives by hand; PyTorch handles it.

5. **Step the optimizer.** The optimizer (AdamW in our case) takes those gradients and updates every parameter slightly in the direction that decreases the loss. One step nudges the weights by a tiny amount — the model is only fractionally better at predicting after a single step. The accumulation of 50,000 of them is what turns random initialization into a working model.

Repeat 50,000 times.

## MPS lies, and we listen for it

Apple's MPS backend (Metal Performance Shaders — the GPU acceleration layer for M-series Macs) is the reason this whole project fits on a laptop. It's also the reason we have a NaN watchdog.

PyTorch on MPS supports float32 and bfloat16. bfloat16 halves memory use and roughly doubles throughput, but the MPS bfloat16 path has known numerical issues at small scale — values silently overflow into NaN, and a NaN gradient corrupts every parameter on the next step. By the time you notice, the loss has spiked to infinity and the model is unrecoverable.

We don't use bfloat16. Every tensor is float32. We don't use `torch.compile` either, because it triggers the same overflow issues even when the eager path is fine.

Even with those precautions, NaNs happen rarely. The script defends itself with a watchdog: if the loss for a step comes back as NaN or infinity, the script rolls back to the most recent checkpoint, halves the learning rate, and keeps going. If the very next step is also NaN, the script bails out — there's a real problem and we should stop instead of continuing to corrupt weights.


## Resumable checkpointing

A 24-hour training run will be interrupted. Battery dies, kernel panics, the OS decides to install an update.

The script writes a full checkpoint every 2,000 steps. Two files end up on disk:

- `checkpoints/base.pt` — the latest checkpoint, overwritten every 2,000 steps. For resumability after a crash.
- `checkpoints/base_best.pt` — the best validation loss so far, overwritten only when a new minimum gets hit during eval. This is the artifact every later stage will load.

Both files contain the model weights AND the optimizer's internal state. AdamW maintains running gradient statistics per parameter; restoring without that state effectively resets the LR adaptation, and the next step looks like step 0 of a fresh run. The optimizer state is roughly as large as the model itself.

Run with `--resume` to pick up where the last `base.pt` left off. Same flag works after any kind of interruption.

## The smoke test

Before kicking off a 24-hour run, you want to know the whole stack actually works.

The smoke test trains a tiny version of the architecture (4 layers, 64 dim, vocab 512) on a tiny corpus of repeating React prose, for 200 steps. The whole thing runs in about 5 seconds.

The assertion is simple: loss should drop well below the random-init baseline of `ln(512) ≈ 6.24`.

Our run:

```
smoke final loss: 0.0648 (initial: 6.2383)
```

The loss doesn't just drop, it cratered. The tiny model overfits the repeating corpus — that's exactly what tiny models do on tiny data, and it's the right signal. Gradients are flowing back through the model, the optimizer is updating weights, and the loss is going down. Every piece in the pipeline is doing its job.

The smoke test does NOT prove the 10M-param run will land at a good loss. What it proves is that nothing in the pipeline is structurally broken — a wrong tensor shape between layers, a mis-wired residual, a sign flipped on the loss, an optimizer that isn't seeing some parameters. Those bugs are cheap to catch now and very expensive to catch 18 hours into the real run.

## How to run this yourself

**1. Make sure Stage 0 and Stage 1 artifacts exist.**

```bash
ls -la data/prose.jsonl checkpoints/tokenizer.json
```

If either file is missing, run the previous stages first. Stage 2 reads both as its first action.

**2. Run the smoke test first.**

```bash
source .venv/bin/activate
pytest tests/test_pretrain_smoke.py -v -s
```

The smoke test takes about 3 seconds to run. If it passes, the pipeline is wired up correctly. If it fails, fix whatever broke before going further.

**3. Encode the data once, standalone.**

```bash
python 2_encode_data.py
```

This script should take about 30 seconds to run. It reads `data/prose.jsonl`, runs every paragraph through the tokenizer (wrapping each one with `<bos>` and `<eos>`), splits the result 95/5 into a training set and a validation set, and writes both to disk as `data/prose_tokens.pt` (~37 MB, ~5.5 million tokens) and `data/val_tokens.pt` (~1.9 MB). 

The pretraining script will reuse these files on startup and skip the re-encoding step on every later run.

**4. Kick off the long run.**

```bash
python 2_pretrain.py 2>&1 | tee /tmp/pretrain.log
```

The `| tee` part captures the full log to disk so we can read it later. The full run takes 18 to 30 hours on an M-series Mac. 


**5. Resume if anything goes wrong.**

```bash
python 2_pretrain.py --resume
```

The script picks up at the most recent checkpoint. The same flag works whether you're recovering from a crash, a closed laptop, or a NaN watchdog rollback — anything that interrupted the previous run.

**6. Watch the model wake up.**

Once the run is going, the script prints two kinds of output to the log. Knowing what each one means is what makes the long wait readable instead of a wall of numbers.

Every 10 steps, you'll see one line that looks like this:

```
step   1500 loss 5.1234 grad_norm 0.8123 lr 0.000300
```

Each of those three numbers is worth understanding.

The **loss** tells you, on the batch the model just looked at, how wrong its predictions were. At step 0, before the model has learned anything, you'd expect this to be near `ln(8192) ≈ 9.01` — that's the loss for a uniformly-random model that thinks every token in the vocabulary is equally likely. You want to watch this number drop quickly during warmup. 

By the end of warmup at step 1,000, it should be somewhere around 5. By step 5,000, somewhere around 4 or below.

The **grad_norm** is the size of the gradient vector before clipping. In healthy training it sits in the 0.5 to 2.0 range. If it spikes way above that on a single step, the model has hit an unusual batch and the gradient clipper is doing its job — that's fine, it's why we have it.

The **lr** is the current learning rate. You'll see it ramp from 0 to 3e-4 over the first 1,000 steps, then slowly decay back down toward 3e-5 over the remaining 49,000 steps. If you ever see it suddenly halve in the middle of a run, the NaN watchdog has fired (more on that in a moment).

Every 500 steps, the script does something more interesting. It pauses training, runs a full validation pass (20 random batches from `val_tokens.pt`, averaged together), and then asks the model to generate a 100-token continuation of the prompt `useEffect is a React hook that`. Both results get printed:

```
--- step 2500 val_loss 1.0248 ---
sample: useEffect is a React hook that runs code after a component renders. The effect runs after the browser shows the new screen, not during the render itself...
```

The **val_loss** is a more honest version of the per-step loss. It runs on data the model didn't train on this step, so it's a closer proxy for how well the model is generalizing rather than just memorizing the training batch. Watching this number drop across evals is the main signal that training is actually working. If val_loss stops dropping and starts climbing, the model has started to overfit, and we're past the point of useful training.

The **sample** is where the model shows you what it has learned, in plain English. Reading these is how you tell whether the loss numbers reflect real progress or a false signal. The expected progression across the run:

```
step 0:       gibberish (random byte tokens)
step 500:     "useEffect is a React hook that ttte aei sssn ..."
step 5000:    real English words, no sentence structure yet
step 15000:   "useEffect is a React hook that runs after each render..."
step 30000+:  coherent React-flavored paragraphs that look like training data
```

You trust both signals together, not either one alone. If the loss drops but the samples stay incoherent, something subtle is broken — almost always a mismatch between the tokenizer and the model (the model is fitting the right token IDs, but the IDs don't decode to anything readable). 

If the samples look great but val_loss plateaus high, the model is probably memorizing one topic and ignoring the rest of the distribution.

Two practical notes about reading the log in real time.

First, when you pipe the script through `tee`, Python's stdout buffer fills slowly — you may not see anything in `/tmp/pretrain.log` for the first 30 to 45 minutes even though training is happening behind the scenes. 

The checkpoint files are the more reliable real-time signal in that case: `base_best.pt` gets a fresh modification time every time validation improves, and `base.pt` gets one every 2,000 steps. If those files are getting newer, training is working, and you can `tail -f /tmp/pretrain.log` later when the buffer finally flushes. If you want unbuffered output from the start, run with `python -u 2_pretrain.py` instead.

Second, if you ever see a line like `!! NaN/Inf loss at step N, attempting recovery !!`, the watchdog has fired. The run has rolled back to the last `base.pt`, halved the learning rate, and is about to keep going. 

That happens once or twice in a normal MPS run and isn't something to worry about. If it fires twice in a row the script bails out, and you should restart the run with `--device cpu`.

**7. Check the artifact when the run completes.**

When the run finishes, the file you care about is `checkpoints/base_best.pt` — the version of the model that hit the lowest validation loss across the whole run. Every later stage of the series loads it as its starting point.

A quick sanity check from Python:

```bash
python -c "
import torch
ckpt = torch.load('checkpoints/base_best.pt', map_location='cpu', weights_only=False)
print('best step:', ckpt['step'])
print('best val_loss:', ckpt['best_val_loss'])
"
```

A healthy run lands `best_val_loss` somewhere in the 1.8–2.5 range. If it stayed above 3.0 by step 5000, the run never recovered from initialization, and Stage 3 won't have a usable starting point — better to debug now than to fine-tune a broken base model.

---

PS: why train from scratch when you could fine-tune Llama 3 on React prose and get a better result in an hour? Because the point of this series is to walk every stage of how an LLM actually gets built, not to ship the best React assistant. A fine-tune skips the architecture, the optimizer, the data pipeline, the LR schedule, and the NaN watchdog. We want to look at all of that.

Next: SFT. We take `base_best.pt`, load the 8K Q&A pairs from `sft.jsonl`, and teach the model the format of an answer — that a question goes in and an answer in `Q: ... \nA: ...` format comes out. The training is shorter (about 30 minutes), and the change in behavior is dramatic.

That's where the model stops being a parrot and starts being something you can ask a question.
