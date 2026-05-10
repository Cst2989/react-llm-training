---
title: "Building a tiny LLM, part 6: from checkpoint to chat window"
excerpt: "How to wrap a 10M-parameter model in a streaming chat UI, in 200 lines of Python and a single HTML file."
publishDate: 2026-05-09
image: '~/assets/images/articles/tiny-llm-chat.png'
category: 'Machine Learning'
readTime: '7 min read'
tags: ['LLM', 'Machine Learning', 'FastAPI', 'React', 'SSE', 'Inference']
---

At the end of part 5 we had `checkpoints/dpo_best.pt`. It's a 10-million-parameter neural network sitting on disk as a 126 MB file of floating-point numbers. To actually USE it, we need to load it into a process, give it a question, and read what it produces.

What's left to do is make it talk. The training is done. The architecture is correct. We have a model and a tokenizer; we just don't yet have anywhere to type a question.

This part is short by training-time standards — no GPUs to wait on, no overnight runs to babysit. But there is still a real engineering surface to handle: the response has to stream token-by-token (otherwise the user stares at dead air for several seconds), the server has to keep one model in memory and serve requests against it, and the browser has to consume a streaming HTTP response and render text as it arrives.

We build a small chat web app: a Python server that loads `dpo_best.pt` and exposes one endpoint, plus a ChatGPT-style React UI in a single HTML file. Run `python 5_chat_server.py`, open `http://localhost:8000/`, and type a React question.

This is part 6 of a 6-part series. The interesting bits of this stage are concentrated in three places: the streaming generation loop on the server, the wire format that carries tokens to the browser, and the React frontend that renders them as they arrive.

This stage has multiple parts:

- **A streaming generation function** that yields decoded text chunks one token at a time.

- **A FastAPI server** that loads the model once and exposes `POST /chat` as a Server-Sent Events stream.

- **A single-file React frontend** loaded from a CDN, no Vite or Webpack toolchain.

- **A ChatGPT-style UI** with an input box, message bubbles, a streaming animation, and a stop button.

## What happens when you press Enter

Before we get into the parts, it's worth walking through one full round trip — what happens between you typing a question into the textarea and the first character of the answer appearing in the assistant's bubble.

**1. The text leaves the browser.** When you press Enter, the textarea handler builds a JSON body — `{message, history}` — and POSTs it to `/chat` via `fetch`. The response body is a `ReadableStream` that the browser reads from as the server writes to it.

**2. The server builds a prompt.** FastAPI parses the JSON, concatenates the previous turns and the new message into a single prompt string in `Q: ...\nA: ...` format, and hands that string to `stream_generate`. From here on, the action is on the server.

**3. The prompt becomes integers.** The tokenizer (loaded once at server startup) splits the prompt string into BPE tokens and maps each one to its integer ID. A 50-character question is roughly 15 to 20 integers in a PyTorch tensor on the GPU (or CPU, depending on the device flag).

**4. The model predicts one token.** The integer tensor passes through 8 transformer blocks. The model outputs logits over all 8,192 vocabulary tokens for every position in the input. We only care about the last position's logits, since they predict the NEXT token.

**5. The next token gets sampled.** The last-position logits go through temperature scaling, top-k filter, top-p filter, softmax, and `torch.multinomial`. Out comes one integer between 0 and 8,191 — the model's choice for the next token.

**6. The token becomes a string chunk.** `stream_generate` appends the new ID to the running response, decodes the entire response from scratch, and yields the new substring (usually a few characters; a partial multi-byte character emits nothing until the next token completes it).

**7. The chunk goes back over the wire.** FastAPI wraps the chunk in the SSE format `data: {"chunk": "useEffect"}\n\n` and writes it to the response stream. uvicorn flushes the bytes to the network.

**8. The browser parses and renders.** The `getReader()` loop in the React app reads the bytes, splits on the `\n\n` delimiter, parses the JSON, and updates the streaming state with the new chunk appended. React re-renders the assistant bubble with the new text plus a blinking cursor at the end.

**9. Repeat until done.** Steps 4 through 8 run once per generated token. After 200 tokens or as soon as the model produces `<eos>`, the loop ends. The server closes the response stream. The frontend moves the accumulated text from the streaming slot into the permanent message list, removes the cursor, and the response is finished.

The whole round trip for a 100-token answer takes about two seconds on an M-series Mac. About 95% of that time lives in steps 4 and 5 (the model forward pass and the sampling). The HTTP, SSE, and React rendering layers add up to almost nothing in comparison — most of the time you're waiting on matrix multiplies, not on networking.

## Where each step lives in the code

The chat app does not introduce a new tokenizer or a new model. It loads the exact `tokenizer.json` produced by Stage 1 (the byte-pair encoding we trained on `prose.jsonl`) and the exact `dpo_best.pt` weights produced by Stage 4. The same BPE that mapped `useState` to a single integer during pretraining maps it to the same integer at inference time. That is essential — the model's embeddings are looked up by integer ID, and using a different tokenizer would mean the integers no longer point at the right vectors.

Here is how the nine steps wire up to the actual files:

```
┌────────────────────────────────────────────────────────────────┐
│  web/index.html  (React from CDN, single file)                 │
│                                                                 │
│  send()  ──►  fetch("/chat", {message, history})               │
│                                                                 │
│  getReader() ◄── SSE stream ──── parse "data: {chunk: ...}"    │
│  setStreamText(accumulated)  ──►  React re-renders bubble      │
└────────────────────┬───────────────────────────────────────────┘
                     │  HTTP POST  +  SSE response
                     ▼
┌────────────────────────────────────────────────────────────────┐
│  5_chat_server.py  (FastAPI + uvicorn)                         │
│                                                                 │
│  @app.post("/chat")                                             │
│    ├─ _build_prompt(message, history)  ─►  "Q: ... \nA:"       │
│    └─ stream_generate(...)              ─►  yields chunks      │
│                                          ─►  wrapped in SSE    │
└────────────────────┬───────────────────────────────────────────┘
                     │
                     ▼
┌────────────────────────────────────────────────────────────────┐
│  chat_utils.py  (sampling loop, shared with smoke tests)       │
│                                                                 │
│  stream_generate(model, tokenizer, prompt, ...):               │
│    prompt_ids = tokenizer.encode(prompt).ids   ◄── Stage 1 BPE │
│    for each token to generate:                                 │
│      logits = model(input_ids)                  ◄── Stage 4   │
│      logits = top_p_filter(logits)              ◄── chat_utils│
│      next_id = torch.multinomial(...)                          │
│      yield tokenizer.decode(response_ids)       ◄── Stage 1 BPE│
└────────────────────┬─────────────────────────────┬─────────────┘
                     │                             │
                     ▼                             ▼
┌──────────────────────────────┐    ┌─────────────────────────────┐
│  model.py                     │    │  checkpoints/                │
│                               │    │    tokenizer.json            │
│  Transformer.forward(x):      │    │    (Stage 1 BPE, 8K vocab)   │
│    8 transformer blocks       │    │                              │
│    (same code that trained    │    │    dpo_best.pt               │
│     in Stages 2 / 3 / 4)      │    │    (Stage 4 weights, 10M)    │
│                               │    │                              │
│                               │    │  Loaded once via             │
│                               │    │  load_for_chat() at startup  │
└──────────────────────────────┘    └─────────────────────────────┘
```

Mapped against the nine flow steps above:

| Step | File | Function |
|---|---|---|
| 1. Text leaves browser | `web/index.html` | `send()` (the React handler) |
| 2. Server builds prompt | `5_chat_server.py` | `_build_prompt()` |
| 3. Prompt becomes integers | Stage 1 tokenizer | `tokenizer.encode(prompt).ids` |
| 4. Model predicts one token | `model.py` | `Transformer.forward()` |
| 5. Next token sampled | `chat_utils.py` | `top_p_filter` + `torch.multinomial` |
| 6. Token becomes a string | Stage 1 tokenizer | `tokenizer.decode(response_ids)` |
| 7. Chunk goes over the wire | `5_chat_server.py` | FastAPI `StreamingResponse` |
| 8. Browser parses and renders | `web/index.html` | the `getReader()` loop |
| 9. Repeat | `chat_utils.py` | the loop inside `stream_generate` |

The whole pipeline is about 350 lines of new code on top of the model and the tokenizer that already existed. The model was the hard part. Wiring it into a chat window is mostly plumbing.

## Loading the model from anywhere else

We loaded the model in Python because the rest of the project is in Python. But the `.pt` file and the `tokenizer.json` are the only artifacts that matter — you can use them from any language with the right libraries. To load a trained model from scratch in any environment, three things are always required:

**1. The weights file.** Our `dpo_best.pt` is a PyTorch `state_dict` — a serialized dictionary mapping parameter names to float tensors. PyTorch can read this directly with `torch.load`. Other runtimes cannot. To use the weights from a non-Python tool, the standard move is to convert the `.pt` once into a portable format. The three common formats are **SafeTensors** (a safer, faster, language-agnostic variant of the same idea — the same weights, in a sane file layout), **ONNX** (Open Neural Network Exchange — the cross-framework standard; the file includes both the weights and the model graph), and **GGUF** (the format `llama.cpp` uses for efficient CPU and Apple Silicon inference). One Python command does the conversion, after which Python is no longer needed at runtime.

**2. The architecture.** Weights are just numbers. Something has to know their shapes and the order to apply them. In Python that's our `model.py`: `Transformer(config)` constructs the empty model, `load_state_dict()` fills it with our trained weights. In a non-Python language, ONNX is the easiest path because the file embeds the architecture as a computation graph; the runtime walks the graph automatically and you don't re-implement attention or RMSNorm yourself. With SafeTensors or `.pt`, you DO have to re-implement the architecture in the target language (or use a framework that already implements it, like `candle` for Llama-shaped models in Rust).

**3. The tokenizer.** The text-to-integer mapping has to be the same as the one used during training. The Hugging Face `tokenizers` library has bindings in Python, Rust, Node, and JavaScript, all of which read the same `tokenizer.json` file we produced in Stage 1. Our BPE works in all of those environments without any conversion. There is also `tokenizers-cpp` for C++ and the Go port `github.com/sugarme/tokenizer`.

The common production patterns, ranked by how often you'll run into them:

- **Python with PyTorch** — what we did. Direct `.pt` load, the model class from `model.py`, no conversion needed. This is what every research lab uses and what most production inference services start with.

- **Python with vLLM or TGI** — Hugging Face's `text-generation-inference` and the open-source `vLLM` are inference-optimized Python servers that handle batching, KV caching, and continuous-token streaming for you. They expect Hugging Face-format models, so for a custom architecture like ours you'd convert the weights to SafeTensors and supply the architecture as a Hugging Face-compatible Python class.

- **Go via ONNX Runtime** — convert `.pt` to ONNX once (`torch.onnx.export(model, dummy_input, "model.onnx")`), then load with `github.com/yalue/onnxruntime_go`. The Go process runs ONNX Runtime as a native dependency and never touches Python at runtime. Tokenize with `github.com/sugarme/tokenizer` reading the same `tokenizer.json`.

- **Rust via candle, ort, or burn** — `candle` is Hugging Face's pure-Rust framework that reads SafeTensors directly. `ort` is an ONNX Runtime wrapper. `burn` is a more general ML framework. Tokenize with the official Hugging Face `tokenizers` Rust crate (the Python `tokenizers` package is a wrapper around this same Rust code).

- **JavaScript via Transformers.js or onnxruntime-web** — both run inference directly in the browser via WebGPU or WASM, no server needed. Convert `.pt` to ONNX, ship the `.onnx` and `tokenizer.json` to the client, run the whole pipeline client-side. Practical for small models like ours; impractical at frontier scale.

- **C++ via libtorch or ONNX Runtime** — `libtorch` is PyTorch's official C++ API and can load `.pt` files directly, no conversion needed. ONNX Runtime works the same way it does in Go.

The decision tree is short. If your serving language is Python, use PyTorch directly and don't convert anything. If your serving language is anything else, convert to ONNX once with `torch.onnx.export` and use ONNX Runtime in your target language. SafeTensors is a third option when the runtime supports it natively, especially in Rust. The conversion is a one-time step that takes a few seconds and produces a file the rest of your stack can use forever.

## Streaming, one token at a time

The naive way to generate a response is to call the model in a loop, append each new token to the running sequence, and return the whole thing once the model produces `<eos>`. With our 10M-param model and a 200-token response, that takes about five seconds. If we wait for the whole answer before showing anything to the user, the page sits there with a blank message bubble for those five seconds and the user wonders if it's broken.

The fix is streaming. As each new token comes out of the model, we decode it to a string and send it to the browser immediately. The user sees characters appearing in real time — the same effect ChatGPT uses to make the wait feel productive instead of empty.

The generation loop is short:

```python
@torch.no_grad()
def stream_generate(model, tokenizer, prompt, ...):
    input_ids = tokenize(prompt)
    response_ids = []
    last_decoded = ""

    for _ in range(max_new_tokens):
        logits = model(input_ids)[:, -1, :] / temperature
        # ... apply top-k and top-p filtering ...
        next_id = sample(logits)
        if next_id == eos_id:
            break
        response_ids.append(next_id)
        input_ids = torch.cat([input_ids, next_id], dim=1)

        full_decoded = tokenizer.decode(response_ids)
        if len(full_decoded) > len(last_decoded):
            yield full_decoded[len(last_decoded):]
            last_decoded = full_decoded
```

There is one subtlety worth calling out. A single token can decode to a partial UTF-8 byte sequence — for example, the first byte of an emoji might land in one token and the rest of its bytes in the next one. Decoding tokens one at a time can produce garbled characters or raise an exception mid-character.

The way we handle this is to maintain the full list of generated token IDs and decode the entire response from scratch on every step. We compare the new full string against what we yielded last time, and yield only the new substring. This is O(N²) in the response length on paper, but at 200 tokens on a small tokenizer the overhead is unmeasurable.

The function is a Python generator (`yield` instead of `return`), so the caller can consume chunks as they're produced without waiting for the whole sequence to finish.

## The backend: FastAPI plus Server-Sent Events

The server has one job: load the model once at startup, then accept questions and stream tokens back. We use FastAPI for the HTTP layer because it has good first-class support for streaming responses, and uvicorn for the actual server.

The endpoint accepts a JSON body with the user's message and the running chat history, builds a Q&A prompt, and returns a streaming response. The wire format is **Server-Sent Events** — a simple text-based protocol where the server writes lines like `data: {"chunk": "useEffect"}\n\n` and the browser parses them as they arrive. SSE is one-way (server-to-client only), text-only, and natively supported by browsers via the `EventSource` API or directly via `fetch` + `ReadableStream`. For our use case (one streaming response per request, no client-to-server messages mid-stream) it is dramatically simpler than WebSockets.

```python
@app.post("/chat")
async def chat(request: ChatRequest):
    prompt = build_prompt(request.message, request.history)

    def event_stream():
        for chunk in stream_generate(model, tokenizer, prompt, ...):
            yield f"data: {json.dumps({'chunk': chunk})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
```

That's the whole endpoint. The `event_stream` Python generator is wrapped in FastAPI's `StreamingResponse`, which writes each yielded line to the response as soon as it's produced, instead of buffering the whole thing. The server has the model and tokenizer in module-level state, loaded once when the script starts up, so no per-request loading cost.

A few notes on what the server does NOT do. It does not authenticate (it's bound to `127.0.0.1` only). It does not persist chat history (the React frontend keeps the conversation in memory and sends the whole transcript with each request). It does not handle concurrent users gracefully (a single shared model, one request at a time). All of those are real concerns for a real product. For a localhost demo, leaving them out keeps the file under 150 lines.

## The frontend: one HTML file, no build step

The frontend is a single `web/index.html` file. It loads React 18 and Babel from a CDN, defines a small chat component inline, and renders the whole UI without any Vite or Webpack toolchain. Total weight on first load: about 200 KB of CDN scripts plus 10 KB of our HTML, CSS, and JSX.

Why this approach? Two reasons. The first is honesty about scope — we are showing off a 10M-parameter language model, not building a production frontend. A separate `frontend/` directory with `package.json`, `vite.config.ts`, and a build pipeline would be more code than the entire training stack. The second is that React loaded from a CDN is genuinely a fine way to ship small one-page apps, and it's worth remembering that.

The chat component holds three pieces of state:

```javascript
const [messages, setMessages] = useState([]);     // the conversation so far
const [input, setInput] = useState("");           // the textarea contents
const [streaming, setStreaming] = useState(false); // is a response in flight?
```

When the user submits, the component appends their message to the conversation, marks the UI as streaming, and starts a `fetch` request to `/chat`. The response body is read with `getReader()` to consume the stream chunk by chunk:

```javascript
const reader = response.body.getReader();
const decoder = new TextDecoder();
let buffer = "";
let accumulated = "";

while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    // SSE messages are separated by blank lines: "data: {...}\n\n"
    const lines = buffer.split("\n\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
        if (line.startsWith("data: ")) {
            const { chunk } = JSON.parse(line.slice(6));
            accumulated += chunk;
            setStreamText(accumulated);
        }
    }
}
```

Every time a new chunk arrives, we update the React state, and the streaming text re-renders with the new content plus a blinking cursor at the end. When the request finishes, we move the accumulated string from the streaming-state slot into the permanent message list.

The rest of the file is layout — a centered column, user messages on the right with gray bubbles, assistant messages on the left without a bubble, an input row at the bottom, a stop button that calls `controller.abort()` to interrupt an in-flight request. ChatGPT-style without trying to be ChatGPT.

## What an ML team would have used instead

We hand-rolled most of this series — the training loop, the data loader, the logging, the hyperparameter management, the DPO loss. That made the code easy to read in an article, but it is not how an ML engineer at a real company runs a training job. Production ML has a substantial tooling layer that we deliberately skipped, and it is worth knowing what it does.

**Training frameworks.** PyTorch is just the math library; the loop that wraps it is usually written on top of one of:
- **PyTorch Lightning** — you define a `LightningModule` with a `training_step` method, and the framework handles device placement, mixed precision, gradient accumulation, distributed training, checkpointing, and validation. The result is roughly 30% of the code we wrote in `pretrain_utils.py` and `2_pretrain.py`.
- **Hugging Face Accelerate** — lighter than Lightning. Wraps an existing PyTorch loop with a handful of decorators that add multi-GPU, mixed precision, and DeepSpeed support without restructuring the code.
- **DeepSpeed** — Microsoft's training framework, focused on memory efficiency. Implements ZeRO sharding, which spreads parameters, gradients, and optimizer state across GPUs so models that don't fit in one card's memory still train.

**Distributed training.** We trained on a single laptop, so this never came up. At any scale beyond hobbyist, training spans multiple GPUs and often multiple machines:
- **PyTorch DDP** (`DistributedDataParallel`) — basic data parallelism. Each GPU gets a copy of the model and trains on a different mini-batch; gradients are averaged across GPUs at every step.
- **PyTorch FSDP** (`FullyShardedDataParallel`) — shards the model itself across GPUs. Required for any model that doesn't fit on a single accelerator.
- **Megatron-LM** (NVIDIA) — combines tensor parallelism, pipeline parallelism, and data parallelism. The de facto stack at the 70B-parameter and beyond scale.

**Experiment tracking.** We printed loss to stdout and read it back later. Real training jobs log to a service:
- **Weights & Biases** (`wandb`) is the de facto industry standard. A few lines of code (`wandb.log({"loss": loss})`) push every metric, hyperparameter, sample completion, and system stat to a hosted dashboard. Multiple runs are compared side-by-side, loss curves plot in real time, and the whole experiment history is searchable.
- **MLflow** is the open-source self-hosted alternative.
- **TensorBoard** is older and simpler; it ships with PyTorch and is good enough if you don't need a hosted dashboard.

**Hyperparameter management and search.** We hardcoded our hyperparameters in `@dataclass` definitions. ML teams use:
- **Hydra** (Facebook) for config-as-YAML — compose configs, override values via the CLI, and run multiple variants from one definition.
- **Optuna** or **Ray Tune** for hyperparameter search — Bayesian or population-based selection of the next configuration to try, based on what worked. You run dozens or hundreds of variants in parallel and the framework picks the winner.
- **wandb sweeps** does the same thing but integrated with the wandb tracking dashboard.

**Specialized fine-tuning libraries.** We implemented SFT and DPO from scratch. Hugging Face has a library for this:
- **TRL** (Transformers Reinforcement Learning) implements SFT, DPO, RLHF (PPO), and a handful of other preference-optimization algorithms on top of any Hugging Face Transformers model. Roughly five lines of code do what our 200 lines of `dpo_utils.py` do, except more efficiently and against well-known correctness baselines.

**Cluster and compute orchestration.** Our model fit on one MacBook. Anything bigger runs on:
- **SLURM**, the HPC scheduler used by most academic and research clusters.
- **Kubernetes + Kueue** or **Ray** in the cloud-native pattern — you submit a "job" and the orchestrator allocates GPUs across the cluster.
- **Modal, RunPod, Replicate, or Lambda Labs** for serverless GPU rentals — cheaper than AWS/GCP/Azure for one-off training runs.

**Data management.** We loaded `prose.jsonl` straight from the filesystem. Larger scale needs:
- **Hugging Face Datasets** — versioned, streaming, deduplicating datasets with built-in train/val splits.
- **WebDataset** — streams shards of compressed `tar` files from cloud storage; works on datasets that don't fit on local disk.
- **DVC** (Data Version Control) — git-like versioning for the data files themselves, so you can pin which exact dataset a given model was trained on.

Stack the above together (Lightning + FSDP + wandb + Hydra + TRL on a SLURM cluster) and the per-stage code we wrote shrinks by roughly 80%. The tradeoff is the time you save on the loop you spend learning each tool's mental model and managing the interactions between them. For a series like this one, where the goal was to show every stage of training a real LLM, none of those tools made the cut — they hide most of the things we wanted you to see. For a real production model, you would not want to be without any of them.

## The model is fluent, not reliable

The point of building the chat UI is to actually use it, and using it is the fastest way to learn what it can and cannot do. Our model is dumb. It is fluent in the right format, and it is wrong a lot of the time.

Here is a real exchange from the running web app, with `dpo_best.pt` loaded and the default sampling settings (`temperature=0.7`, `top_k=40`, `top_p=0.9`):

> **Q:** What is the difference between useReducer and useState?
>
> **A:** useState is a better fit when the next state depends on the previous state in a complex way. useState is a simpler fit when the state is a single value or a small object.

That answer is wrong twice. The first sentence has the two hooks swapped — `useReducer` is the one that fits complex state transitions, `useState` is the simpler one. The two sentences then also contradict each other, both naming `useState` for opposite cases. A React developer reading that would catch the bug in three seconds. The model produced it without hesitation and would happily defend it if you asked a follow-up.

Here is another exchange, with the same model and the same settings:

> **Q:** What is useCallback?
>
> **A:** The initial value passed to useState is only used on the first render. On every render after that, React ignores the initial value and returns the current state instead. This means changing the initial value argument later has no effect on a component that is already mounted.

That answer is correct prose about a real React behavior. It is also a complete non-answer to the actual question. The user asked about `useCallback`; the model produced a paragraph about `useState`'s initial-value semantics. Nothing in the response acknowledges the mismatch. Every word is plausible and grammatically correct, and the entire paragraph is off-topic.

This kind of failure is not a one-off. Ask the model about a hook that doesn't exist (`What is useFakeHook?`) and it will confidently invent a definition. Ask it for the order in which `useEffect` cleanup functions run during unmounting and you will get an answer that sounds correct but mixes up the order. Ask it about a concept it has seen many times in training and you will usually get a right answer, presented in exactly the same confident tone as the wrong ones. None of the failures get flagged. Every answer arrives in the same two-to-four-sentence shape.

This is the ceiling at 10 million parameters. The model has learned the SHAPE of an answer to "what is the difference between X and Y?" — a comparative two-sentence response with the right vocabulary. It has not reliably learned which name maps to which behavior. `useState` and `useReducer` appear in similar contexts in our training prose, and our model does not have the capacity to lock down which name pairs with which definition.

Lowering the sampling temperature (`--temperature 0.3 --top-k 10`) often produces a correct answer on questions like this one — less randomness means the model picks the more likely token at each step, and the more-likely token is more often correct. But "often" is not "always," and at the end of the day this is what 10 million parameters can do on this kind of question. It is approximately the same ceiling GPT-2 hit at the same scale before OpenAI scaled it to 1.5 billion parameters. The tokenizer, the architecture, and the training recipe all scale up cleanly. Reliability does not scale down — it is a function of parameter count and data quality, both of which we deliberately constrained.

## How to run this yourself

**1. Make sure all three checkpoints exist.**

```bash
ls -la checkpoints/base_best.pt checkpoints/sft_best.pt checkpoints/dpo_best.pt
```

You'll want all three for the comparison below. If any are missing, run the corresponding stage.

**2. Install the new dependencies.**

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

The Stage 5 changes added `fastapi` and `uvicorn` to `requirements.txt`. If you've been following along, you already have the rest.

**3. Run the smoke test first.**

```bash
pytest tests/test_chat_smoke.py tests/test_chat_utils.py -v
```

Should take about 2 seconds and pass.

**4. Start the server.**

```bash
python 5_chat_server.py
```

Defaults to `dpo_best.pt`. The server prints the localhost URL and waits for requests:

```
Loading checkpoints/dpo_best.pt on mps...
Loaded. Model has 10,490,112 parameters, context window 256.
Open http://127.0.0.1:8000/ in your browser.
```

**5. Open the UI in a browser.**

`http://127.0.0.1:8000/` shows the empty state with four example questions. Click one, or type your own, and read the response stream in.

To compare the three checkpoints (the article above uses a `dpo_best.pt` example), restart the server with a different `--checkpoint`:

```bash
python 5_chat_server.py --checkpoint checkpoints/sft_best.pt
python 5_chat_server.py --checkpoint checkpoints/base_best.pt
```

The differences are usually visible at a glance. The base model produces React prose but ignores the Q&A format and tends to drift into unrelated paragraphs. The SFT model answers in the right shape but with less reliable content. The DPO model is the same shape as SFT, but with cleaner direct answers and noticeably less hedging.

## How to make a React LLM production-ready

If you actually want to ship a React assistant — one that knows React better than most humans, admits when it doesn't know, and produces working code you can run — there are three concrete things to do. None of them are research problems anymore. They're standard product engineering, the same recipe Cursor, Codeium, and the AI features in ChatGPT and Claude follow.

**1. Skip Stage 2 and start from a frontier open-weights base model.**

Replace our 24-hour pretraining run with a download. Pull Llama 3 8B (or 70B), Qwen 2.5, or whatever the current open-weights frontier is. These models are already pretrained on trillions of tokens of internet text. They already know English, programming, and React in general terms. The hard part of Stage 2 is already done by Meta, Alibaba, or whoever published the weights.

Then run our Stage 3 (SFT) and Stage 4 (DPO) on top, except scale up the data. Throw out the 100K synthetic paragraphs from Stage 0 (their quality is capped at "what one Claude prompt can produce"). Replace them with curated real sources: the official React docs, the React source code, well-reviewed Stack Overflow answers with high vote counts, real pull request descriptions on the React repository, well-vetted tutorial archives. Build a few hundred thousand high-quality Q&A pairs from those sources for SFT, and a few thousand preference pairs from the same sources for DPO. The training pipeline barely changes; only the data and the starting checkpoint do.

This is the single biggest delta. A 70B-parameter base model fine-tuned on real React data is approximately 7,000 times bigger than what we built and is trained on data that has been read by humans first. Most of the reliability gap closes here.

**2. Add refusal as a first-class skill in the training data.**

Our model never refuses to answer. Our `sft.jsonl` has 8,000 question-answer pairs and zero of them are refusals. To fix this, build a separate dataset of refusal examples and mix it into the SFT data:

- Questions about hooks and APIs that don't exist (`useFakeHook`, `useEffectAsync`).
- Questions outside React's domain ("how do I configure my dishwasher?").
- Ambiguous questions ("is this approach correct?" without enough context).
- Dangerous-to-guess questions ("what was added in React 21?" — there is no React 21).

For each one, write the gold response: "I don't have reliable information about this," "this is not a React concept," "could you share the code so I can give a specific answer," and so on. A few thousand examples is enough to shift the model's behavior — when it sees a question that doesn't match a confident pattern in the training data, refusal becomes the more likely next token.

DPO then strengthens this. Build preference pairs where the **chosen** answer is an honest "I don't know" and the **rejected** answer is a confidently wrong invention. The model learns that refusal beats hallucination on calibration-sensitive prompts.

The second technique that helps here is **retrieval-augmented generation** (RAG): at inference time the model gets a search function over the React docs, retrieves the relevant sections before answering, and cites them in its response. If the search returns nothing relevant, the model says so. RAG anchors the answer to a verifiable source instead of whatever the weights happened to memorize.

**3. Wire up tool use so the model can run code.**

The most useful thing a React assistant can do is produce a working component you can see running in the same window. To make our model do this, three things have to happen:

First, **define the tools** as structured output formats the model emits in its responses. Something like `<render_component lang="jsx">...</render_component>` or a JSON-formatted function call. The format is your choice; the standards are documented in OpenAI's, Anthropic's, and Google's API guides.

Second, **add tool-use examples to the training data.** Several thousand SFT examples where the gold response includes a tool call in the right format alongside (or instead of) prose. The model has to see what the format looks like and when to use it.

Third, **build the frontend dispatcher.** When the chat UI sees a tool call in the streaming response, it pulls the code out, opens a sandboxed iframe (using Sandpack, react-live, or a similar React-in-browser sandbox), evaluates the JSX, and renders the result next to the assistant's message. The output of the render — errors, console output, the rendered DOM — is fed back into the model's context for the next turn.

This is the same pattern Claude's artifacts and ChatGPT's Canvas use. It is not a research problem; dozens of open-source projects implement it end-to-end.

Do all three — frontier base model with curated data, calibrated refusal training, tool use for live code — and you have approximately what an enterprise React copilot looks like. The recipe is well understood. The remaining work is data curation and compute spend, both of which scale with how good you want the final assistant to be.

---

PS: that's the whole series. Six stages, each its own Python script and its own short article. 

Stage 0 generated the data with Claude. 
Stage 1 trained a tokenizer on the data. 
Stage 2 pretrained a 10-million-parameter transformer for 24 hours of laptop runtime, ending with a model that produces React prose. 
Stage 3 fine-tuned that model on Q&A pairs in 5 minutes, teaching it the answer format.
Stage 4 ran DPO on preference triples in 5 more minutes, nudging the model toward better answers. 
Stage 5 wrapped it in a chat window. The whole pipeline lives in one repository, runs on a single laptop, and produces a working (if unreliable) React Q&A model.

The point was never the model. The point was that every stage of how a real LLM gets built is a thing you can hold in your head and run yourself.

We built it from scratch.
