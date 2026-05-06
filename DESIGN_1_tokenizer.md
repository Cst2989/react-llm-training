# DESIGN_1: Tokenizer

## Goal

Train a Byte Pair Encoding tokenizer on `data/prose.jsonl`, save it to `checkpoints/tokenizer.json`. Every later stage loads this file and uses it for encoding and decoding.

## Why train our own tokenizer

Using a pretrained tokenizer (GPT-2's, Llama's) means our 8K vocabulary slots get filled with tokens optimized for general internet text. Common React terms like `useEffect`, `useState`, and `useMemo` end up multi-token (`use`/`Effect`, `use`/`State`, etc.), which wastes context length and forces the model to learn that two tokens together mean one concept.

Training on our own corpus lets the BPE merges discover that `useEffect` is a common contiguous string and assign it a single token. This compresses our context length significantly — a typical Q&A pair might be 80 tokens with a custom tokenizer vs. 130 with GPT-2's.

## Algorithm

BPE (Byte Pair Encoding), implemented via the HuggingFace `tokenizers` library. We do not implement BPE from scratch. The library is fast (Rust under the hood), well-tested, and produces a portable JSON file the rest of the pipeline can load.

## Configuration

```python
VOCAB_SIZE = 8192
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
```

**Pre-tokenization.** Whitespace + punctuation. Splits the input into chunks before BPE merges run, so merges never cross a whitespace boundary. This prevents pathological merges like `the_word` (where `_` is the space) from forming.

**Byte-level fallback.** Yes. Every byte in 0–255 gets a base token. This guarantees the tokenizer can encode any input — no `<unk>` tokens at inference time, even for characters that didn't appear in training.

**Lowercase.** No. Preserve case. `useState` and `usestate` are different in code; the tokenizer needs to learn that `useState` is the canonical form.

**Normalization.** Strip accents off, normalize Unicode to NFC. Our training data is already ASCII-only after the Stage 0 format filter, but the normalization is cheap insurance.

## Special tokens

- `<pad>` — padding token. Used when batching variable-length sequences. Must have ID 0 so masked positions are easy to identify (`tokens != 0`).
- `<bos>` — beginning of sequence. Prepended to every sequence during training and inference.
- `<eos>` — end of sequence. Appended during training so the model learns to stop. During SFT it sits at the end of the response.
- `<unk>` — unknown. Should never actually be produced because of byte-level fallback, but reserved as a safety net.

These four IDs (0, 1, 2, 3) are reserved before BPE merges fill the remaining 8188 slots.

## Training data

Read the `text` field from every line of `data/prose.jsonl`. Stream into the tokenizer trainer; do not load the whole file into memory (it's only 40MB so this is precaution rather than necessity).

Do NOT include `sft.jsonl` or `dpo.jsonl` in tokenizer training. Those datasets are smaller and would skew the merges toward Q&A formatting tokens. The pretraining corpus is large and stylistically uniform — the right base for vocabulary discovery.

## Sanity checks after training

The script prints these after training so we can spot problems before moving on:

**Vocabulary size.** Should be exactly 8192. If significantly less, BPE ran out of merges (corpus too small or too uniform).

**Top 20 tokens by frequency.** Should include common React terms (`use`, `useState`, `useEffect`, `component`, `render`, `state`, `prop`) within the first 100 IDs. If they're not there, the corpus is wrong.

**Round-trip test.** Encode and decode 5 sample sentences. Output should match input character-for-character (modulo the leading `<bos>`).

**Tokens-per-Q&A measurement.** Encode 100 random SFT records, report mean and max token count. We expect the mean around 60–90 tokens, max under 200. If max exceeds 256 (the context length), Stage 3 will need to truncate, which is a problem worth knowing about now.

## Output format

The HuggingFace `tokenizers` library serializes to a single JSON file. Save it to `checkpoints/tokenizer.json`. This file fully describes the tokenizer — vocabulary, merge rules, normalizer config, pre-tokenizer config, post-processor — and is the only file later stages need.

Loading is one line: `Tokenizer.from_file("checkpoints/tokenizer.json")`. No separate vocab/merges files.

## What this stage produces

After this stage runs:

- `checkpoints/tokenizer.json` — single self-contained file, ~500KB
- Stdout output reporting vocabulary size, top tokens, round-trip success, and SFT token statistics

Stage 2 loads this tokenizer to encode the pretraining corpus into integer IDs.
