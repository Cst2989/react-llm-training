---
title: "Building a tiny LLM, part 1: the data problem"
excerpt: "Why you can't train a 10M-parameter model on Stack Overflow, and what you do instead."
publishDate: 2026-05-06
image: '~/assets/images/articles/tiny-llm-data.png'
category: 'Machine Learning'
readTime: '7 min read'
tags: ['LLM', 'Machine Learning', 'AI', 'Training', 'Synthetic Data']
---

Let's say you want to train a tiny 10-million-parameter LLM that answers React questions. Like Sonnet, but a thousand times smaller, running on your laptop, and only good at one thing.

The first decision isn't the model architecture or the training loop, it's the data.

The obvious answer is "scrape Stack Overflow and the React docs." That answer is wrong (and maybe ilegal I dont know I'm not Mark Zuckerberg). 

We need React data, and what better way to get it than using Claude itself. This is part 1 of a 5-part series. In this part, we build a Python script that calls the Claude API to generate a ~30MB dataset to train our model on, for around $90 in API costs.

This script will have multiple parts:

- **A system prompt** that pins Claude's vocabulary.

- **A topic sampler.** The script picks what each batch is about.

- **Three filters** Validation for length, vocabulary, and format.

- **Prompt caching** on the system prompt to reduce cost.

- **Append-only JSONL writes.** In case the API crashes.

## The capacity problem

A model under ~125M parameters cannot learn coherent English from raw web text. Stack Overflow is too diverse. The React docs alone are too diverse. Too many ways to phrase the same idea, too many synonyms, too many topics that bleed into each other.

The model spends 30% of its capacity learning that "useEffect" and "useState" are tokens that exist, with no leftover for grammar.

The TinyStories paper from Microsoft Research showed the way to do this: constrained vocabulary plus consistent style lets sub-10M models produce fluent paragraphs. 

They did it for kids' stories. We're doing it for React.

```python
# model.py — locked across every training stage
VOCAB_SIZE  = 8_192     # 8K tokens. Total. The whole language.
EMBED_DIM   = 256
N_LAYERS    = 8
N_HEADS     = 8
# ~10M parameters
```

8K vocabulary tokens. Every synonym Claude generates is something the model has to memorize from a fixed budget. That's the constraint every section after this one is fighting for.

## Three datasets, three jobs

What we need are three files, each one feeding a different training stage:

**`prose.jsonl`** — 100K self-contained paragraphs about React. Used in pretraining, where the model learns English and React vocabulary by predicting the next token over a huge stream of text.

**`sft.jsonl`** — 8K question-and-answer pairs in a fixed `Q: ... \nA: ...` template. Used in supervised fine-tuning, where the model learns the *format* of an answer.

**`dpo.jsonl`** — 2.5K preference triples: a prompt, a "chosen" (correct) answer, and a "rejected" (plausibly wrong) answer. Used in Direct Preference Optimization, where the model learns to push probability away from outdated patterns and toward correct ones.

One line per file looks like this:

```json
// prose.jsonl
{"text": "useState is a React hook that lets a component remember a value between renders. You call it with an initial value, and it returns an array with the current value and a setter function."}

// sft.jsonl
{"prompt": "Q: How do I prevent a component from re-rendering too often?\nA:", "response": " Wrap the component with React.memo. This makes React skip re-rendering when props have not changed."}

// dpo.jsonl
{"prompt": "Q: How do I prevent a component from re-rendering too often?\nA:", "chosen": " Wrap the component with React.memo...", "rejected": " You should use shouldComponentUpdate in your class component to control re-renders."}
```

Note the leading space on every `response` and `chosen` field. BPE tokenizers treat ` Use` and `Use` as different tokens, so we always emit one leading space and never make the model learn both forms.

Generating these files is what we call Stage 0. The training itself is split into five more stages, each one its own Python script:

- **Stage 1** — train a tokenizer on `prose.jsonl` (turn text into integer IDs the model can compute on)
- **Stage 2** — pretrain the model on the tokenized prose, the long one, 18-30 hours
- **Stage 3** — fine-tune the pretrained model on `sft.jsonl`
- **Stage 4** — apply DPO using `dpo.jsonl`
- **Stage 5** — load the final model and actually chat with it

The scripts are fully decoupled — they don't import from each other, share memory, or even run in the same Python process. Each one reads its inputs from disk, writes its outputs to disk, and exits. The next stage starts fresh.

Why bother with that? Because each stage takes hours, and crashes happen. If Stage 2 dies 14 hours into pretraining, you don't want to regenerate 100K paragraphs and re-train the tokenizer to get back to where you were. You re-run Stage 2 against the existing files. 

The disk is the only thing that survives between runs, so the disk is the source of truth.

## The generation loop

Stage 0, the part this article is about, is a Python script that calls Claude in a loop until the three files are full.

Each iteration is the same shape: pick a topic according to the quota (`useEffect`, `useState`, etc.), build a prompt, send it to the Anthropic API, parse back a JSON array of records, run each record through quality filters, append the survivors to disk.

```python
async def generate_prose(cfg, client):
    written = count_lines(cfg.prose_path)        # resume from where we left off
    while written < cfg.prose_target:
        topic = weighted_topic_choice(TOPICS, rng)
        records = await call_claude(
            SYSTEM_PROMPT,
            f"Generate {cfg.batch_size} paragraphs about {topic}.",
        )
        for record in records:
            ok, _ = validate_paragraph(record)
            if ok:
                append_record(cfg.prose_path, {"text": record})
                written += 1
```

Then repeat. For the prose dataset alone, this runs about 3,300 times before the file hits 100K records.

We ask Claude for 30 records per call, not 1. The API has fixed per-request overhead — network round-trip, the system prompt being read, etc. — so batching cuts that overhead by 30x. And we run up to 8 calls concurrently with `asyncio.Semaphore`. 

Sequential would take a week. Unbounded would slam the rate limits and lose half the calls to retries.

The model we ask is a recent Claude — Sonnet 4.6 by default. A cheaper or older model would generate data with exactly the diversity we're trying to avoid. 

Quality of generation directly determines quality of training, so the model choice is the one place we don't compromise on cost.

The next sections are about how to constrain what Claude actually writes.

## Vocabulary discipline

The system prompt that generates each paragraph contains a vocabulary guide. **"use" not "leverage". "make" not "instantiate". "show" not "render"** (except when describing the React render method). "fast" not "performant".

The model has 8K vocabulary tokens to learn. If we let Claude generate freely, it gives us every synonym imaginable and we waste 30% of capacity on "modify" vs "mutate" vs "change". So we constrain. The same word every time.

The system prompt is also locked to 2-5 sentence paragraphs, present tense, no first person, no rhetorical questions, no markdown.

```text
CRITICAL CONSTRAINTS:
- Each paragraph is 2 to 5 sentences. Never longer.
- Use only simple, common English words. Avoid metaphors and rare verbs.
- Use present tense. No "would", no "could", no conditionals.
- No first person ("I", "we"). No rhetorical questions.
- Each paragraph stands alone. No "as mentioned above".
- No code blocks. Describe code in prose only.
```

The narrower we keep it, the more capacity the model has for the topics it does cover.

## Topic quotas

React is a big domain. We don't sample evenly across it. We set quotas.

```python
TOPICS = {
    "useState": 0.10,
    "useEffect": 0.15,           # most-discussed hook
    "useMemo": 0.05,
    "useCallback": 0.05,
    "useRef": 0.04,
    "useContext": 0.04,
    "useReducer": 0.03,
    "components_props": 0.10,
    "rendering": 0.08,
    "common_mistakes": 0.08,     # "why does X happen" questions
    # ... 6 more, weights sum to 1.0
}
```

`useEffect` gets 15% because it's the most-discussed hook. `useState` gets 10%. `useMemo` and `useCallback` get 5% each. "Common mistakes" gets 8% because it generates the kind of "why does this happen" question developers actually ask. 

Sixteen topics, weights summing to 1.0, every batch picks a topic and the model generates content for that topic.

The narrower the topic set, the more capacity per topic. 

We don't include Next.js, Redux, testing, or bundling. Not because they're not React-adjacent. Because adding them halves the capacity available for actual React.

## Quality filters as the safety net

We don't trust the model 100%. Every generated record passes through three filters before it's allowed on disk:

**Length.** Paragraphs must be 50-500 characters. Q&A answers must be longer than the question and shorter than 600 characters.

**Vocabulary banlist.** "Leverage", "utilize", "robust", "comprehensive", "seamlessly" — and every inflection of each. "In this article", "as mentioned", "let's", "we'll". The model occasionally slips even with a strict system prompt; the filter catches the slip.

**Format.** Reject markdown code fences, HTML tags, and smart quotes — anything we don't want the model reproducing in its own outputs later.

```python
def validate_paragraph(text: str) -> tuple[bool, str]:
    if not paragraph_length_ok(text):
        return False, "length"
    if not vocabulary_ok(text):
        return False, "vocab"
    if not format_ok(text):
        return False, "format"
    return True, ""
```

If a record fails any filter, it's logged with the reason and we ask the API for another.

In our full run, the filters caught 0 prose records out of 100K, 644 SFT pairs out of 8K (about 8%), and 5 DPO triples out of 2.5K. Prose at zero means the system prompt did the whole job — the filter never had to fire. SFT is where the 8% rejection rate is real: the answer constraints are tighter than for prose, and the model sometimes slips into hedging language or emits a code block despite the rule against it.

The final dataset has only records that passed all three.

## Prompt caching, and the gotcha that cost me an afternoon

We send the same system prompt thousands of times — once per batch of 30 paragraphs, ~3,300 batches for prose alone. The Anthropic API can cache that prefix so we only pay full price for it once.

The mechanic is straightforward. Mark a content block with `cache_control`, and the API caches everything up to that point:

```python
response = await client.messages.create(
    model="claude-sonnet-4-6",
    system=[{
        "type": "text",
        "text": SYSTEM_PROMPT,                    # the cached prefix
        "cache_control": {"type": "ephemeral"},   # cache up to here
    }],
    messages=[{
        "role": "user",
        "content": "Generate 30 paragraphs about useState.",  # varies per call
    }],
)
```

The first call writes the cache (1.25x the input price). Every subsequent call reads it back at 0.1x. The user message is after the breakpoint, so it stays outside the cache and varies freely.

For this to work at all, the system prompt has to be **byte-stable** across calls. Anything that varies — a timestamp, a request ID, even a "today's date is…" preamble — invalidates the cache for everything after it. So vocabulary guides, style constraints, and examples all live in the system prompt; only `n` and `topic` go in the user message.

### The gotcha

I wrote the system prompt the way the design called for: vocabulary guide, constraints, output format. About 380 tokens. Set up `cache_control`. Ran a smoke. Looked at `usage.cache_read_input_tokens` to confirm the cache was hitting.

Zero. Not just zero reads — zero writes too. The API was silently ignoring the `cache_control` marker.

Buried in the docs:

> Minimum cacheable prefix is model-dependent. Shorter prefixes silently won't cache even with a marker — no error, just `cache_creation_input_tokens: 0`.

| Model | Minimum |
|---|---|
| Sonnet 4.6 | 2048 tokens |
| Opus 4.7, Haiku 4.5 | 4096 tokens |

The 380-token prompt was 5x under the Sonnet minimum. The marker did nothing.

The fix: pad the system prompt past 2048 tokens with content that earns its place. Few-shot example paragraphs, an extended vocabulary guide, an explicit phrases-to-avoid list, a worked output example. About 25 example paragraphs got us to 2,217 tokens — over the threshold, and a side benefit: the examples improved generation quality because the model now had concrete demonstrations of the desired voice.

Same trick for the SFT and DPO system prompts. Each one carries 15+ example Q&A pairs or chosen/rejected demonstrations.

### What it actually saves

The article version of "prompt caching saves 80%" is misleading. It saves 80% on the **cached portion of input tokens**, not on total cost.

In our workload, output dominates. Each prose call:
- ~2,200 tokens of cached input read at $0.30/M (effective): **$0.0007**
- ~20 tokens of user message at $3/M: ~$0
- ~1,500 tokens of output at $15/M: **$0.022**

Output is 95% of per-call cost. Caching saves the input portion, which is ~20% of total cost — useful but not transformative. Realistic numbers for the full run:

| | With caching | Without caching |
|---|---|---|
| Prose (~3,300 calls) | ~$77 | ~$96 |
| SFT (~270 calls) | ~$10 | ~$11 |
| DPO (~100 calls) | ~$3 | ~$3 |
| **Total** | **~$90** | **~$110** |

Still worth doing. ~$20 saved on a $110 run is real money, and the cache also reduces the rate of running into input-token rate limits at scale. But the framing matters: caching is a 20% optimization here, not a 5x one.

## Append-only writes mean it's resumable

A 4-8 hour run will crash. Network blip, rate limit, your laptop closing. Crashes happen.

Every record is written to disk in append mode the moment it passes the filters. Crashing mid-batch loses at most one batch, not the entire run.

```python
def count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    return sum(1 for line in open(path) if line.strip())

def append_record(path: str, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
```

On restart, the script counts existing lines in each output file and continues from there. There is no in-memory state to lose. The disk is the cursor.

## The final shuffle

The output files end up sorted by topic. All the `useState` records first, then all the `useEffect`, then `useMemo`. This is bad for training. 

The model would see all `useState` content in one window and learn it as a cluster instead of as part of a broader pattern.

After all generation is done, the script shuffles each file with a fixed seed.

```python
def shuffle_file(path: str, seed: int) -> None:
    with open(path) as f:
        lines = [line for line in f if line.strip()]
    random.Random(seed).shuffle(lines)
    with open(path, "w") as f:
        f.writelines(lines)
```

Topics interleave. The seed makes it reproducible. Downstream stages get one continuous mixed stream of React content.

## How to run this yourself


**1. Get an API key.** Sign in at [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys), create a key, copy it. New accounts get a small amount of free credits — enough to cover the smoke run.

**2. Put it in `.env`.**

```bash
cp .env.example .env
# open .env, replace the placeholder with your real key
```

**3. Run a smoke test first.** A few cents, takes about 30 seconds.

```bash
source .venv/bin/activate
set -a && source .env && set +a
python 0_generate_data.py --prose-target 30 --sft-target 10 --dpo-target 5 --max-concurrency 2
```

Watch the progress prints. 

What we get: three small files in `data/`. If anything errors out — auth, network, malformed JSON — fix it before going further.

**4. Verify the prompt cache is hitting.** This is the cost-critical check. Drop a temporary print in `gen_api.py` right after the `client.messages.create` call:

```python
print(
    f"  cache_read={response.usage.cache_read_input_tokens} "
    f"cache_create={response.usage.cache_creation_input_tokens}"
)
```

Wipe the smoke files and re-run, this time serialized so the calls land in order:

```bash
rm data/*.jsonl
python 0_generate_data.py --prose-target 90 --sft-target 30 --dpo-target 10 --max-concurrency 1
```

The first prose call shows `cache_create=2217 cache_read=0`. Calls 2 and 3 show `cache_read=2217 cache_create=0`. Same pattern for SFT and DPO (each has its own cache entry — three writes, then reads). 

If `cache_read` stays at 0 anywhere, the cache isn't hitting and the full run will cost ~20% more than it should.

Revert the print: `git restore gen_api.py`.

**5. Eyeball the smoke data.**

```bash
head -3 data/prose.jsonl
head -3 data/sft.jsonl
head -3 data/dpo.jsonl
```

Paragraphs should be 2-5 sentences, present tense, no markdown, no banlisted words. Q&A answers should be direct. DPO `rejected` answers should be plausibly bad — recommending class components, mutating state, giving vague non-answers.

**6. Run the full thing.**

```bash
rm -f data/*.jsonl   # optional clean start
python 0_generate_data.py
```

The script is resumable. If it crashes — rate limit, network blip, your laptop closing — just rerun. It counts existing lines in each output file and continues from there.

When it finishes:

```
data/prose.jsonl   ~25MB, 100K paragraphs
data/sft.jsonl      ~3MB, 8K Q&A pairs
data/dpo.jsonl      ~2MB, 2.5K triples
```

~30MB total. That's the training data for the rest of the series.

---

PS: why don't we just buy a curated React dataset? Because at this scale and shape, it doesn't exist. The whole point of this exercise — the article series this is part 1 of — is to walk every stage of how a real LLM gets built, at a scale that fits on a laptop.

The data stage is where most of the leverage lives.

Next: tokenization. We take the prose corpus and turn it into the 8,192-token vocabulary the model will actually compute on. That's where the leading-space discipline from the SFT format starts to pay off, and where you find out that "useState" isn't one token — it's two.
