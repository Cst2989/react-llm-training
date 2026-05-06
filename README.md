# react-tiny-llm

A from-scratch implementation of a tiny language model that answers React questions. The point is to walk every stage of how real LLMs are built — pretraining, supervised fine-tuning, and preference optimization — at a scale that runs on a laptop.

This is the design document for an article about how LLMs work. The model itself is the demonstration. Output quality is secondary to having every stage of the pipeline be honest, readable, and reproducible.

## What this is and isn't

This is a ~10M parameter decoder-only transformer trained on synthetic React content, then fine-tuned for Q&A, then nudged with DPO. After all stages, it produces short React answers that are mostly grammatical and occasionally correct.

This is not a useful tool. It is not competitive with any production model. It exists to make the pipeline real.

## Why synthetic data

Models under ~125M parameters cannot learn coherent English from raw web text. Stack Overflow, Reddit, and even cleaned-up React docs are too diverse — too much vocabulary, too many phrasings, too many topics. The model spends its capacity learning that "useEffect" and "useState" are tokens that exist, with no leftover capacity for grammar.

The TinyStories paper (Microsoft Research, 2023) showed that a synthetic dataset with constrained vocabulary and consistent style lets sub-10M models produce fluent paragraphs. We replicate that approach: generate the corpus with Claude, with strict instructions on vocabulary and sentence shape, and train on that.

## Repository layout

```
react-tiny-llm/
├── README.md
├── DESIGN_0_data.md         # Synthetic data generation
├── DESIGN_1_tokenizer.md    # BPE tokenizer training
├── DESIGN_2_pretrain.md     # Base model pretraining
├── DESIGN_3_sft.md          # Supervised fine-tuning
├── DESIGN_4_dpo.md          # Direct Preference Optimization
├── DESIGN_5_chat.md         # Inference and sampling
├── data/
│   ├── prose.jsonl          # Pretraining corpus (~40MB)
│   ├── sft.jsonl            # Instruction/response pairs (~5MB)
│   └── dpo.jsonl            # Preference triples (~2MB)
├── checkpoints/
│   ├── tokenizer.json
│   ├── base.pt
│   ├── sft.pt
│   └── dpo.pt
├── 0_generate_data.py
├── 1_train_tokenizer.py
├── 2_pretrain.py
├── 3_sft.py
├── 4_dpo.py
├── 5_chat.py
├── model.py                 # Shared transformer architecture
├── data_utils.py            # Tokenization, batching, dataset loaders
└── requirements.txt
```

Each numbered script consumes the previous stage's output and writes its own. State passes between stages as files on disk, never as in-memory objects. Any stage can be rerun without redoing earlier ones.

## Shared conventions

These apply across every stage. If something here conflicts with a stage doc, the stage doc wins.

**Framework.** PyTorch. No HuggingFace `Trainer`, no `accelerate`, no `lightning`. The training loops are written by hand because the article needs them visible.

**No `torch.compile`.** Broken on Mac. Slower without it, but reliability matters more than throughput at this scale.

**Devices.** Code supports `mps`, `cpu`, and `cuda`. Default to `mps` on Mac with a `--device cpu` fallback flag. Watch for NaN/Inf during MPS training; if loss diverges, restart on CPU.

**Precision.** float32 throughout. bfloat16 is unstable on MPS. The model is small enough that memory is not a constraint.

**Seeds.** Every script accepts `--seed` (default 42) and seeds Python, NumPy, and PyTorch at the top.

**Checkpoints.** Each stage saves to `checkpoints/<stage>.pt`. Checkpoint format is a single dict with keys `model_state_dict`, `optimizer_state_dict`, `step`, and `config`. The `config` field is a dict of every hyperparameter used so checkpoints are self-describing.

**Logging.** Plain stdout. `print(f"step {step} loss {loss:.4f}")`. No wandb, no tensorboard. If we want curves, we redirect stdout to a file and plot it after.

**Configuration.** Hyperparameters live in a `Config` dataclass at the top of each script. No YAML files, no argparse mazes. Command-line flags only for things that vary between runs (device, seed, checkpoint path).

## Model dimensions (locked across all stages)

These are fixed once and used by `model.py`. Every stage reads them from the saved config in the checkpoint.

| Parameter         | Value | Notes                                              |
|-------------------|-------|----------------------------------------------------|
| Vocabulary size   | 8192  | Smaller than TinyStories' 10K because narrower domain |
| Context length    | 256   | Halved from TinyStories' 512 because Q&A is short  |
| Embedding dim     | 256   |                                                    |
| Number of layers  | 8     |                                                    |
| Number of heads   | 8     | Per-head dim = 32                                  |
| FFN hidden dim    | 1024  | 4x embed dim, standard transformer ratio           |
| Dropout           | 0.1   | Pretraining only; 0.0 for SFT and DPO              |

Total parameters: roughly 10M. This is the smallest size where the literature has shown coherent paragraph-level output is achievable in a narrow domain.

## Architecture choices (locked)

Decoder-only transformer. Pre-norm (LayerNorm before each sub-block, not after). RoPE for positional encoding rather than learned or sinusoidal. SiLU activation in the FFN. No bias terms in linear layers. Tied input/output embeddings.

These match what every modern small LLM uses (Llama, Mistral, Qwen). They are not negotiable in the article — using outdated choices like learned positional embeddings would be a knowledge cutoff signal.

## Training schedule budget

These are estimates for an M-series Mac. Real numbers will vary; the article should report what actually happened.

| Stage      | Wall clock target | Notes                                               |
|------------|-------------------|-----------------------------------------------------|
| Stage 0    | 4–8 hours         | API-bound; runs unattended, can be done overnight   |
| Stage 1    | 5 minutes         |                                                     |
| Stage 2    | 18–30 hours       | The long one. Coherence appears around 30% through. |
| Stage 3    | 1–3 hours         |                                                     |
| Stage 4    | 1–2 hours         |                                                     |
| Stage 5    | Instant           |                                                     |

Total: roughly 24–48 hours of compute, a day or two of API generation.

## What "done" looks like at each stage

Stated explicitly so we know when to stop training and move on. None of these are precise metrics; the article values readable progress over benchmark numbers.

**After Stage 2 (pretraining).** Given a prompt like `"useEffect is a React hook that"`, the model produces a coherent continuation in React-flavored English. Cannot answer questions in Q&A format.

**After Stage 3 (SFT).** Given `"Q: what is useEffect?\nA:"`, the model produces a short answer. Format-aware. Quality is unreliable.

**After Stage 4 (DPO).** Same Q&A format, fewer outdated or vague answers. Recognizably trying to be helpful within its capacity.

## Reading order

For someone going through this for the first time, read the design docs in order:

1. `DESIGN_0_data.md` — what we generate and why
2. `DESIGN_1_tokenizer.md` — turning text into IDs
3. `DESIGN_2_pretrain.md` — the long one, where the model learns English
4. `DESIGN_3_sft.md` — teaching the format
5. `DESIGN_4_dpo.md` — preference shaping
6. `DESIGN_5_chat.md` — inference

Each stage doc assumes the previous ones exist on disk.
