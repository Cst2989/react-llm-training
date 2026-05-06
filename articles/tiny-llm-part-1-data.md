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

The first decision isn't the model architecture. It's not the training loop. It's data.

The obvious answer is "scrape Stack Overflow and the React docs." That answer is wrong (and maybe ilegal I dont know I'm not Mark Zuckerberg). Here's what we actually built, eight pieces at a time.

## The capacity problem

A model under ~125M parameters cannot learn coherent English from raw web text. Stack Overflow is too diverse. The React docs alone are too diverse. Too many ways to phrase the same idea, too many synonyms, too many topics that bleed into each other.

The model spends 30% of its capacity learning that "useEffect" and "useState" are tokens that exist, with no leftover for grammar.

The TinyStories paper from Microsoft Research showed the way to do this: constrained vocabulary plus consistent style lets sub-10M models produce fluent paragraphs. 

They did it for kids' stories. We're doing it for React.

## Three datasets, three jobs

What we need are three files, each one feeding a different training stage:

**`prose.jsonl`** — 100K self-contained paragraphs about React. Used in pretraining, where the model learns English and React vocabulary by predicting the next token over a huge stream of text.

**`sft.jsonl`** — 8K question-and-answer pairs in a fixed `Q: ... \nA: ...` template. Used in supervised fine-tuning, where the model learns the *format* of an answer.

**`dpo.jsonl`** — 2.5K preference triples: a prompt, a "chosen" (correct) answer, and a "rejected" (plausibly wrong) answer. Used in Direct Preference Optimization, where the model learns to push probability away from outdated patterns and toward correct ones.

Generating these files is what we call Stage 0. The training itself is split into five more stages, each one its own Python script:

- **Stage 1** — train a tokenizer on `prose.jsonl` (turn text into integer IDs the model can compute on)
- **Stage 2** — pretrain the model on the tokenized prose, the long one, 18-30 hours
- **Stage 3** — fine-tune the pretrained model on `sft.jsonl`
- **Stage 4** — apply DPO using `dpo.jsonl`
- **Stage 5** — load the final model and actually chat with it

The scripts don't import from each other. They don't share memory. They don't even run in the same Python process. Each one reads its inputs from disk, writes its outputs to disk, and exits. The next stage starts fresh.

Why bother with that? Because each stage takes hours, and crashes happen. If Stage 2 dies 14 hours into pretraining, you don't want to regenerate 100K paragraphs and re-train the tokenizer to get back to where you were. You re-run Stage 2 against the existing files. 

The disk is the only thing that survives between runs, so the disk is the source of truth.

## The generation loop

Stage 0, the part this article is about, is a Python script that calls Claude in a loop until the three files are full.

Each iteration is the same shape: pick a topic according to the quota (`useEffect`, `useState`, etc.), build a prompt, send it to the Anthropic API, parse back a JSON array of records, run each record through quality filters, append the survivors to disk. Then repeat. For the prose dataset alone, this runs about 3,300 times before the file hits 100K records.

We ask Claude for 30 records per call, not 1. The API has fixed per-request overhead — network round-trip, the system prompt being read, etc. — so batching cuts that overhead by 30x. And we run up to 8 calls concurrently with `asyncio.Semaphore`. Sequential would take a week. Unbounded would slam the rate limits and lose half the calls to retries. Eight is the sweet spot.

The model we ask is a recent Claude — Sonnet 4.6 by default. A cheaper or older model would generate data with exactly the diversity we're trying to avoid. Quality of generation directly determines quality of training, so the model choice is the one place we don't compromise on cost.

The next sections are about how to constrain what Claude actually writes.

## Vocabulary discipline

The system prompt that generates each paragraph contains a vocabulary guide. **"use" not "leverage". "make" not "instantiate". "show" not "render"** (except when describing the React render method). "fast" not "performant".

This is the whole game.

The model has 8K vocabulary tokens to learn. If we let Claude generate freely, it gives us every synonym imaginable and we waste 30% of capacity on "modify" vs "mutate" vs "change". So we constrain. The same word every time.

The system prompt is also locked to 2-5 sentence paragraphs, present tense, no first person, no rhetorical questions, no markdown. The narrower we keep it, the more capacity the model has for the topics it does cover.

4️⃣ Topic quotas

React is a big domain. We don't sample evenly across it. We set quotas.

`useEffect` gets 15% because it's the most-discussed hook. `useState` gets 10%. `useMemo` and `useCallback` get 5% each. "Common mistakes" gets 8% because it generates the kind of "why does this happen" question developers actually ask. Sixteen topics, weights summing to 1.0, every batch picks a topic and the model generates content for that topic.

The narrower the topic set, the more capacity per topic. We don't include Next.js, Redux, testing, or bundling. Not because they're not React-adjacent. Because adding them halves the capacity available for actual React.

5️⃣ Quality filters as the safety net

We don't trust the model 100%. Every generated record passes through three filters before it's allowed on disk:

**Length.** Paragraphs must be 50-500 characters. Q&A answers must be longer than the question and shorter than 600 characters.

**Vocabulary banlist.** "Leverage", "utilize", "robust", "comprehensive", "seamlessly" — and every inflection of each. "In this article", "as mentioned", "let's", "we'll". The model occasionally slips even with a strict system prompt; the filter catches the slip.

**Format.** No markdown code fences. No HTML tags. No smart quotes. Anything we don't want the model to reproduce in training, we strip out at the source.

If a record fails any filter, it's logged with the reason and we ask the API for another. The final dataset has only records that passed all three.

6️⃣ Prompt caching is most of the cost story

The system prompt is roughly 600 tokens. We send it thousands of times — once per batch of 30 paragraphs, ~3,300 batches for the prose dataset alone. Without caching, you pay the full input price every call. With caching: 1.25x the first time (cache write), then 0.1x for every subsequent call (cache read).

That saves about 80% of input tokens across the run. The full data generation lands at $15-30 instead of $100+.

The whole architecture of the prompts is built around this one feature.

The system prompt has to be byte-stable across calls. No timestamps. No per-request IDs. No "today's date is..." preamble. Anything that varies invalidates the cache for everything after it. The variable bits — "Generate 30 paragraphs about useState" — go in the user message, after the cache breakpoint.

If you don't think about caching when you design the prompt, you pay 5x for the same output. I see this in production code all the time.

7️⃣ Append-only writes mean it's resumable

A 4-8 hour run will crash. Network blip, rate limit, your laptop closing. Crashes happen.

Every record is written to disk in append mode the moment it passes the filters. Crashing mid-batch loses at most one batch, not the run. On restart, the script counts existing lines in each output file and continues from there. Re-running a finished generation is a no-op.

There is no in-memory state to lose. The program is a cursor; the disk is the source of truth.

8️⃣ The final shuffle

The output files end up sorted by topic. All the `useState` records first, then all the `useEffect`, then `useMemo`. This is bad for training. The model would see all `useState` content in one window and learn it as a cluster instead of as part of a broader pattern.

After all generation is done, the script shuffles each file with a fixed seed. Topics interleave. The seed makes it reproducible. Downstream stages get one continuous mixed stream of React content.

---

PS: why don't we just buy a curated React dataset? Because at this scale and shape, it doesn't exist. The whole point of this exercise — the article series this is part 1 of — is to walk every stage of how a real LLM gets built, at a scale that fits on a laptop.

The data stage is where most of the leverage lives. Get this wrong and every stage downstream produces garbage no matter how clean the training code is. The model only learns what you feed it.

Next: tokenization. We take the prose corpus and turn it into the 8,192-token vocabulary the model will actually compute on. That's where the leading-space discipline from the SFT format starts to pay off, and where you find out that "useState" isn't one token — it's two.
