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

We need React data, and what better way to get it than using Claude itself. This is part 1 of a 5-part series. In this part, we build a Python script that calls the Claude API to generate a ~60MB dataset to train our model on, for under $30 in API costs.

The whole script splits into two jobs. The first job is making Claude's output usable as training data: a system prompt that pins the vocabulary, a topic-weighted sampler so the distribution stays where we want it, and three filters that reject anything that slipped through. The second job is keeping the run survivable: prompt caching reuses the same system prompt across thousands of calls and cuts the input bill by ~80%, and append-only JSONL writes records to disk one at a time so a crash mid-run never costs more than the current batch.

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

The final dataset has only records that passed all three.

## Prompt caching is most of the cost story

The system prompt is roughly 600 tokens. We send it thousands of times — once per batch of 30 paragraphs, ~3,300 batches for the prose dataset alone. 

Without caching, you pay the full input price every call. 

With caching: 1.25x the first time (cache write), then 0.1x for every subsequent call (cache read).

That saves about 80% of input tokens across the run, which puts the full data generation at $15-30 instead of $100+.

The whole architecture of the prompts is built around this one feature.

The system prompt has to be byte-stable across calls. Anything that varies — a timestamp, a request ID, even a "today's date is…" preamble — invalidates the cache for everything after it. 

The variable bits ("Generate 30 paragraphs about useState") go in the user message, after the cache breakpoint:

```python
response = await client.messages.create(
    model="claude-sonnet-4-6",
    system=[{
        "type": "text",
        "text": SYSTEM_PROMPT,                    # ~600 tokens, byte-stable
        "cache_control": {"type": "ephemeral"},   # cache this prefix
    }],
    messages=[{
        "role": "user",
        "content": "Generate 30 paragraphs about useState.",  # varies per call
    }],
)
```

The `cache_control` marker tells the API to cache everything up to that point. The user message comes after, so it's outside the cached prefix. Same system prompt, different user message — the cache hits every time.

If you don't think about caching when you design the prompt, you pay 5x for the same output.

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

---

PS: why don't we just buy a curated React dataset? Because at this scale and shape, it doesn't exist. The whole point of this exercise — the article series this is part 1 of — is to walk every stage of how a real LLM gets built, at a scale that fits on a laptop.

The data stage is where most of the leverage lives.

Next: tokenization. We take the prose corpus and turn it into the 8,192-token vocabulary the model will actually compute on. That's where the leading-space discipline from the SFT format starts to pay off, and where you find out that "useState" isn't one token — it's two.
