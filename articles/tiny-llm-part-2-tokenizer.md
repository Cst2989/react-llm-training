---
title: "Building a tiny LLM, part 2: the tokenizer problem"
excerpt: "Why GPT-2's tokenizer wastes our context, and what 5 minutes of BPE training gets us instead."
publishDate: 2026-05-07
image: '~/assets/images/articles/tiny-llm-tokenizer.png'
category: 'Machine Learning'
readTime: '6 min read'
tags: ['LLM', 'Machine Learning', 'BPE', 'Tokenizer', 'Training']
---

The 30MB of React prose we generated in part 1 is text. Our model needs integers to understand it.

That conversion is the tokenizer's job. The obvious answer is to grab GPT-2's tokenizer (or Llama's, or any pretrained one) and call it a day. 

But a tokenizer trained on general internet text doesn't know `useState` is one concept, so it splits it into `use` + `State`. 

Multiply that across the entire dataset and 30% of our 256-token context length goes to multi-token forms of identifiers we already know are common.

Then what we do is run 5 minutes of BPE training on our own data.

BPE — Byte Pair Encoding — is the algorithm. It walks our dataset, finds the most frequent adjacent character pair, merges them into a new token, and repeats until it hits the target vocab size. 

Frequency decides the merges; we don't tell it which patterns matter.

This is part 2 of a 5-part series. We use HuggingFace's `tokenizers` library to turn `prose.jsonl` into a single ~550KB `tokenizer.json` file that every later stage loads with one line.

What we're building:

- **A BPE tokenizer** trained on our prose, not someone else's.

- **Four special tokens** locked at IDs 0–3 (`<pad>`, `<bos>`, `<eos>`, `<unk>`).

- **256 byte-fallback tokens** so any UTF-8 input is encodable.

- **Five sanity checks** that print to stdout after training.

- **One artifact** that the rest of the pipeline depends on.

## Why GPT-2's tokenizer wastes our budget

Pretrained tokenizers come with their merges already locked. GPT-2's vocabulary was built from internet text, so it knows that "the" is one token, "ing" is one token, "https" is one token. It does not know `useState` is one token, because in GPT-2's training dataset that string was rare enough to never merit a merge.

When we encode `useState` with GPT-2, we get `use` + `State`. Two tokens. Same for `useEffect`, `useMemo`, `useCallback`, `useRef`, `useContext`.

We have an 8,192-token vocabulary and a 256-token context window. Every duplicate concept that gets multi-tokened is capacity we can't spend on grammar. 

The whole point of training our own tokenizer is to recover that capacity.

```python
# with GPT-2's tokenizer
tokens = ["use", "State", "(", "0", ")"]                      # 5 tokens

# with ours
tokens = ["useState", "(", "0", ")"]                          # 4 tokens
```

A typical Q&A pair runs about 130 tokens through GPT-2's tokenizer. Through ours it runs 68.

## What BPE finds in our dataset

Walked through on a tiny input, the algorithm looks like this:

```python
# step 1: count adjacent pairs
"the cat" -> [t,h,e, ,c,a,t]    # adjacent pairs: th, he, e_, _c, ca, at

# step 2: merge the most common (th in this dataset)
"the cat" -> [th,e, ,c,a,t]

# step 3: repeat until vocab_size hit
```

The merges that win are the ones that appear most often. On general English text those are `the`, `ing`, `tion`. On our React dataset they're `Ġuse`, `Ġcomp`, `useState`, `useEffect` — where `Ġ` is the encoder's marker for a leading space. `Ġuse` is the same string as ` use`, distinct from `use` mid-word. (More on why bytes get mapped to weird unicode characters in the ByteLevel section below.)

We don't implement BPE from scratch. The HuggingFace `tokenizers` library has a Rust-backed implementation that finishes in under a second on our dataset. 

The output is a single JSON file that every later stage loads with `Tokenizer.from_file(...)`.

## The 8K-token layout

The 8,192 IDs are reserved in three blocks.

```
ID 0–3      4 special tokens     <pad>, <bos>, <eos>, <unk>
ID 4–259    256 byte tokens      every UTF-8 byte gets one
ID 260+     7,932 BPE merges     filled by training
```

The four special tokens are non-negotiable.

**`<pad>`** is the padding token, locked at ID 0. Training happens in batches, and every sequence in a batch has to be the same length so it can sit in a single tensor. Real text varies in length, so we pad the shorter sequences with this token to bring them up to a fixed size. 

ID 0 specifically because empty tensors initialize to zero — `torch.zeros(...)` gives an already-padded sequence for free, and the attention mask Stage 2 uses to ignore pad positions is just `tokens != 0`.

**`<bos>`** marks the beginning of every sequence (ID 1). The model needs something to condition on for its first prediction; without a starting token, "what comes next" has no input. 

Every training sequence starts with bos, every inference call starts with bos. The model learns "what comes after bos" as the start of the distribution — without that consistent starting point, the first token would be guesswork.

**`<eos>`** marks the end (ID 2). During training, the model sees `<eos>` at the end of every sequence — it learns "this is what stopping looks like." 

During inference, generation runs until the model produces `<eos>` itself. Without it, a generated answer would never naturally end; we'd have to truncate at a hardcoded length and hope the model didn't cut off mid-sentence.

**`<unk>`** is the safety net (ID 3). With our byte-level fallback (next section), every UTF-8 byte is encodable, so unk should never actually fire. We reserve the slot anyway because the BPE constructor takes it as a parameter, and because the vocabulary layout needs to stay stable across runs.

A regression in this ordering would silently break Stage 2. So we have an explicit assertion that runs after training:

```python
def assert_special_token_ids(tokenizer):
    expected = {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}
    for token, expected_id in expected.items():
        assert tokenizer.token_to_id(token) == expected_id
```

The 256 byte tokens cover the second block. They guarantee the tokenizer can encode any input — even characters that didn't appear in training. Our prose is ASCII-clean (the Stage 0 format filter rejected anything else), but a single user inputting an emoji at inference time shouldn't break the tokenizer.

The remaining 7,932 IDs get filled by BPE merges, in order of merge frequency. Token 260 is the first merge BPE made, token 8,191 is the last.

## ByteLevel

The mechanic above sounds simple. Picking the actual configuration in HuggingFace's library is where I lost an afternoon.

The first thing I tried matched the design literally: `Whitespace` pre-tokenizer (splits on whitespace and punctuation, exactly what we want), `BPEDecoder` (the standard one), and 256 byte tokens added via the trainer's `special_tokens` parameter.

It trained. The vocab size was right. Special token IDs were right. Then the round-trip test ran:

```
input:    'useState is a React hook.'
decoded:  'useStateisaReacthook.'
```

The spaces were gone, because `Whitespace` pre-tokenizer splits on whitespace and **discards** it. `BPEDecoder` concatenates tokens with nothing between them. 

There's no mechanism in this pair to put the spaces back.

Same time, the 256 byte tokens added via `special_tokens` were being marked as **special**. The `decode()` method defaults to `skip_special_tokens=True`, so byte tokens were silently stripped from any output that contained them.

The fix is GPT-2's approach: `ByteLevel` for both the pre-tokenizer AND the decoder. `ByteLevel` maps every byte to a special unicode character — space becomes `Ġ`, tab becomes `Ċ`, every byte 0–255 gets a unique mapping. The matching decoder reverses the mapping. This way spaces survive.


## The training pipeline

The pipeline is a 12-line function. We read the prose file, then we build the tokenizer and the trainer, we start training and we save the result.

```python
def train_tokenizer(prose_path, output_path, vocab_size=8192):
    tokenizer = build_tokenizer()
    trainer = build_trainer(vocab_size, special_tokens=SPECIAL_TOKENS)
    tokenizer.train_from_iterator(iter_prose_texts(prose_path), trainer=trainer)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)
    return tokenizer
```

`iter_prose_texts` is a generator over `prose.jsonl` — yields one paragraph at a time, never loads the file. At 25MB this is precaution rather than necessity, but the next stage's prose dataset could be much larger.

We don't include `sft.jsonl` or `dpo.jsonl` in tokenizer training. Those are smaller and would skew the merges toward Q&A formatting tokens (`Q`, `A`, `:`, `\n`). The pretraining dataset is large and stylistically uniform — exactly the right base for vocabulary discovery.

## Five sanity checks

Each one prints to stdout after training, and each one catches a specific failure mode that's much cheaper to fix now than three stages later.

**Vocabulary size.** The first thing we print is `tokenizer.get_vocab_size()`, and it should match what we asked for (`8192` by default). BPE caps short when the dataset doesn't have enough unique adjacent character pairs to merit that many merges — that happens if the dataset is too uniform (a single sentence repeated, say) or too small.

A vocab of 5000 when we asked for 8192 means the model's output projection layer ends up the wrong size, and Stage 2 fails to load the architecture. We assert the size matches before saving, so this fails loudly now instead of silently 18 hours into pretraining.

**Special token IDs.** We print `pad=0 bos=1 eos=2 unk=3` and assert each one. Stage 2 uses `tokens != 0` to build the attention mask that tells the model which positions to ignore. If `<pad>` ends up at any other ID — because someone reorders the `special_tokens` list, say — the mask is wrong and the model trains on padding.

The check is a four-line function: read each token's ID via `tokenizer.token_to_id()`, compare against the expected dict, raise on mismatch. It's the cheapest possible defense against a regression that would silently break every later stage.

**Top 20 merge tokens.** We print the first 20 vocab entries after the reserved range (IDs 260–279), sorted by ID. BPE assigns IDs in merge order, and merge order roughly tracks frequency on the training set, so these are the most-frequently-merged sub-words.

On English-flavored text they should be common short patterns: `Ġt`, `he`, `Ġa`, `Ġthe`. If they're not — if the top merges are punctuation runs, weird unicode characters, or only digits — the dataset is corrupted or we accidentally trained on the wrong file. The eyeball test is the cheapest way to catch a bad input.

**Round-trip on 5 React sentences.** We encode each sentence to token IDs, decode the IDs back to a string, and assert the result matches the original.

This is the canary test that caught the Whitespace+BPEDecoder bug from the section above. Without it, the tokenizer would silently strip whitespace from every input, and Stage 2 would train on `useStateisaReacthook` instead of `useState is a React hook`. The model would learn very strange grammar.

**SFT token-length stats.** We sample 100 Q&A pairs at random, encode each as `prompt + response`, and report mean / min / p95 / max token counts. Stage 3 fine-tunes on these pairs in a fixed 256-token context window. If max exceeds 256, Stage 3 has to either truncate (losing the end of the answer) or skip the record (shrinking the training set).

Knowing the distribution now means we don't discover the problem partway through Stage 3. We expected mean 60–90 and max under 200, based on the design's estimate.

```
SFT token-length stats (100 samples):
  sample_size: 100
  mean:        68.4
  min:         52
  p95:         83
  max:         98
```

Mean 68. Max 98. No truncation needed. Stage 3 can use the full sequence.

## What training got us

The actual training finished in 0.74 seconds. (The Rust backend is the reason.)

```
$ python 1_train_tokenizer.py
training...
saved tokenizer to checkpoints/tokenizer.json (553.6 KB)
```

Then the encoding test:

```python
>>> tok = Tokenizer.from_file("checkpoints/tokenizer.json")
>>> tok.encode("useState").tokens
['useState']                    # 1 token, id=1034
>>> tok.encode("useEffect").tokens
['useEffect']                   # 1 token, id=679
>>> tok.encode("useMemo").tokens
['useMemo']                     # 1 token, id=851
>>> tok.encode("useCallback").tokens
['useCallback']                 # 1 token, id=841
```

`useRef`, `useContext`, `component`, `render`, `props`, `state` — all single tokens. Every React identifier the dataset used frequently got compressed.

`React.memo` is the exception. The pre-tokenizer's regex splits on the `.`, so `React.memo` always becomes three tokens: `React`, `.`, `memo`. That's by design — we don't want BPE merging across punctuation, because the model needs to learn that `.` is a real separator (between identifiers, in JSX prop access, in version numbers).


## How to run this yourself

Three steps.

**1. Make sure prose.jsonl exists.** If you haven't run Stage 0, do that first:

```bash
ls data/prose.jsonl
```

If it's missing, see part 1 of this series.

**2. Train.**

```bash
source .venv/bin/activate
python 1_train_tokenizer.py
```

Watch the progress prints. End on the sanity-check section — verify that vocab size is 8192, special token IDs are at 0/1/2/3, the round-trip checks all pass, and the SFT max is under 256.

**3. Verify the file is loadable.**

```bash
python -c "from tokenizers import Tokenizer; \
  t = Tokenizer.from_file('checkpoints/tokenizer.json'); \
  print('vocab:', t.get_vocab_size()); \
  print('useState:', t.encode('useState').ids)"
```

You should see `vocab: 8192` and a single integer for `useState`. If `useState` encodes to two integers, something went wrong with the dataset.

## What's actually in the file

`tokenizer.json` is the entire tokenizer serialized as JSON. No model weights, no neural network — just a config block, a vocabulary table, and a list of merge rules. About 550KB, all human-readable if you open it in an editor.

```json
{
  "model": {
    "type": "BPE",
    "vocab": {
      "<pad>": 0,
      "<bos>": 1,
      "<eos>": 2,
      "<unk>": 3,
      "!": 4,
      ...
      "useEffect": 679,
      "useState": 1034,
      ...
    },
    "merges": [
      ["Ġ", "t"],
      ["h", "e"],
      ["Ġ", "a"],
      ...
    ]
  },
  "pre_tokenizer": { "type": "ByteLevel", ... },
  "decoder":       { "type": "ByteLevel", ... },
  "normalizer":    { "type": "Sequence",  ... }
}
```

Two parts do the actual work.

The **vocab** is a lookup table mapping token strings to integer IDs — 8,192 entries. When we encode `useState`, the encoder finds `useState` in this table and returns `1034`. When we decode `1034`, it walks the same table the other way.

The **merges** is the ordered list of 7,932 BPE merge rules. When the encoder hits a string that isn't in the vocab as a single token, it falls back to character level and applies merges in priority order until it can't merge anymore. The order is what makes BPE deterministic: the same input always produces the same tokens.

No learned weights, no matrix multiplications — just a vocabulary and a set of merge rules.

## How later stages use it

Every later stage in the series starts with one line:

```python
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file("checkpoints/tokenizer.json")
```

**Stage 2 (pretraining)** encodes every paragraph in `prose.jsonl` into integer IDs and trains the transformer on the resulting sequence — predicting one ID at a time, given the previous 256.

**Stage 3 (SFT)** encodes each `prompt + response` pair as a single sequence. The training loss flows only through the response tokens, but the prompt has to be encoded with the same vocab the model was pretrained on, otherwise the IDs don't line up with the embeddings.

**Stage 4 (DPO)** encodes prompt/chosen/rejected triples and pushes the model toward the chosen sequences and away from the rejected ones.

**Stage 5 (chat)** encodes the user's question, runs it through the model to get output IDs, and decodes the result back to a string for display.

Same file, every stage. If we ever lose `tokenizer.json`, the IDs the model has learned stop mapping to anything readable — the weights would be intact and useless.

---

PS: why not just use a bigger vocabulary, say 32K, and let the merges include even more compound tokens? Because vocab size shows up directly in model parameters. The output projection layer is `(embed_dim, vocab_size)`, and at our scale (`embed_dim=256`) growing vocab from 8K to 32K adds 6.1M parameters — more than half the model's total budget — for compression we don't need.

Next: pretraining. We turn this tokenizer plus `prose.jsonl` into a sequence of ~10M integers, feed them through a randomly-initialized transformer 18 to 30 hours, and watch the model start to produce coherent React prose. That's where it stops being a data pipeline and starts being an LLM.
