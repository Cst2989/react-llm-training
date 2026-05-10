---
name: writing-articles
description: Drafting and editing technical articles in Dan Neciu's voice for the articles/ folder of this project (the react-tiny-llm series) or similar long-form pieces. Use when writing a new article, rewriting a section, or auditing draft prose against the established style.
---

# Writing Articles in Dan Neciu's Voice

This skill captures the voice rules extracted from auditing six published articles in `docs/examples/` plus edits applied to the first article in `articles/`. Use it whenever drafting or editing prose for `articles/` (or any piece meant to read like Dan's other writing).

## The shape of a Dan article

**Frontmatter (required):**

```markdown
---
title: "Sentence-case title with a strong claim or hook"
excerpt: "One line that previews the punchline, not the topic."
publishDate: YYYY-MM-DD
image: '~/assets/images/articles/<slug>.png'
category: 'JavaScript' | 'React' | 'AI' | 'Machine Learning' | etc.
readTime: 'N min read'
tags: ['Tag1', 'Tag2', 'Tag3', 'Tag4', 'Tag5']
---
```

**Standard structure:**
1. Concrete opener (a moment, a scenario, a question) — anchors the abstract topic to something the reader has experienced
2. The claim or tension — what's wrong with the default, what's surprising, what the reader will learn
3. Body in `## Title-Case Headers` that state arguments, not just topics
4. Closing punch — short, calls back to the opener, resolves the tension
5. Optional `## References` with bullet links
6. Optional course CTA at the very end

## Voice rules

### 1. Open with a concrete moment

| Yes | No |
|---|---|
| "Last month, I opened a pull request from a colleague." | "useEffect is one of the most misunderstood hooks in React." |
| "Three days ago, I had a problem." | "Today we'll look at custom ESLint rules." |
| "If you've ever connected Claude to Figma..." | "MCP is a protocol for AI agents." |

The opener is a story, a scenario, or a question the reader has already silently asked. Never an abstract topic introduction.

### 2. First person, direct, unhedged

- "I started naming my effect functions about a year ago."
- "I'll take that deal."
- "I've seen this done wrong at large enterprises."

Confident but never preachy. Contractions everywhere (`don't`, `it's`, `you're`). No "this article will explore", no "as we'll see", no "in conclusion".

### 3. Knock down the obvious-but-wrong default

The argumentative spine of most articles:
- Most devs reach for X (the default)
- Why X is wrong / where it falls down
- What to do instead

Examples:
- "Most devs reach for WebSockets the moment they hear 'real-time.' It's muscle memory at this point. … But if your data only flows in one direction, you probably don't need WebSockets."
- "The obvious answer is 'scrape Stack Overflow and the React docs.' That answer is wrong."

Frame the default sympathetically (you've done it too), then dismantle it.

### 4. Specific numbers, never vague magnitudes

| Yes | No |
|---|---|
| "200 lines, four useEffect calls" | "a long file with several effects" |
| "50-100K employee companies" | "large enterprises" |
| "$15-30 instead of $100+" | "much cheaper" |
| "spent a solid minute reading through" | "took a while to read" |
| "3,300 batches for the prose dataset alone" | "thousands of API calls" |

Concrete numbers anchor the reader. If you can find a real number, use it.

### 5. Short paragraphs. Single-sentence emphasis.

Long paragraphs are split aggressively. Single-sentence paragraphs carry weight:

> That last comment stuck with me.

> That's it. That's the entire architecture.

> Name your effects.

When a sentence is doing real work, give it a paragraph of its own. The reader's eye gets a beat to absorb it.

### 6. Headers state claims, not topics

| Yes | No |
|---|---|
| `## The default is wrong` | `## Background` |
| `## Naming Reveals Too Much Responsibility` | `## Naming` |
| `## Where SSE wins` / `## Where WebSockets win` | `## Comparison` |
| `## Five Effects Became Three` | `## Refactoring` |

A header should make a mini-argument or set up a tension. The reader scrolling through should be able to read just the headers and get the gist.

### 7. Self-aware asides in parentheses

Used sparingly, parenthetical asides add personality without breaking flow:

- "(again)" — when noting a recurring pattern
- "(maybe ilegal I dont know I'm not Mark Zuckerberg)"
- "(now Stage 4, slated for ES2027)"

The aside is specific and slightly funny. Not generic ("by the way", "interestingly").

### 8. Define terms in a single bold sentence

When introducing a technical term:

- "An **iterator** is an object that produces values one at a time, on demand."
- "A **tool** is a named function our app exposes to agents, with typed inputs defined by a JSON Schema."

Bold the term, define it in one sentence, move on.

### 9. Acknowledge tradeoffs honestly

Don't oversell. Show the other side:

- "Sure. WebSocket is a browser API too."
- "There's a case for WebSockets specifically in AI chat: you keep the session alive on the same connection."
- "I'd rather configure CORS than leave tokens sitting in the JS runtime."

The reader trusts you more when you've already conceded the obvious counter-arguments.

### 10. Anchor abstract claims in real-world experience

| Abstract | Anchored |
|---|---|
| "Storing tokens in localStorage is risky." | "I've seen this done wrong at large enterprises. 50-100K employee companies storing tokens in localStorage." |
| "Refactoring effects can simplify components." | "About a year ago, I was working on a Next.js project with five effects in a Mapbox component… Five effects became three." |

When stating a principle, follow it with a moment from your own work.

### 11. The closing line calls back to the opener

The last line of the article is short, punchy, and resolves the tension introduced at the top:

- After 5,000 words on naming useEffect: **"Name your effects."**
- After arguing for SSE over WebSockets: **"It doesn't get simpler than `Content-Type: text/event-stream` and a `res.write()`."**
- After arguing not to default to WebSockets: **"It's always a mistake."**

Short. Definitive. Earned by the article.

## Anti-patterns (do not write)

### A. Triple-parallel "No X. No Y. No Z."

This is the cardinal sin. The user has flagged this pattern multiple times.

**Don't:**
- "No timestamps. No per-request IDs. No 'today's date is...' preamble."
- "No markdown code fences. No HTML tags. No smart quotes."
- "They don't import from each other. They don't share memory. They don't even run in the same Python process."

**Why it's bad:** Mechanical rhythm, sounds like a checklist read aloud, telegraphs that the writer ran out of variation.

**Do instead — weave the items into a sentence:**
- "Anything that varies — a timestamp, a request ID, even a 'today's date is…' preamble — invalidates the cache for everything after it."
- "Reject markdown code fences, HTML tags, and smart quotes — anything we don't want the model reproducing later."
- "The scripts are fully decoupled — they don't import from each other, share memory, or even run in the same Python process."

**General rule:** If you find yourself writing three parallel short sentences in a row, stop. Either fold them into one sentence with em-dashes/commas, or vary the structure so each sentence has a different shape.

This applies to:
- "X is too Y. X is too Y. Too many X."
- "They don't X. They don't Y. They don't Z."
- "No X. No Y. No Z."
- "X would Y. X would Y. X would Y."
- Any 3-in-a-row parallel construction.

(Two-in-a-row is usually fine — it reads as deliberate contrast. Three is the threshold.)

### B. Referencing things the reader hasn't been introduced to

If you mention "Stage 3" or "the cache breakpoint" or "the postprocess layer", make sure the reader already knows what that is. Each section must follow naturally from what the reader now knows.

When the spec mentions "Stage 1 reads prose.jsonl", check whether the reader has been told what Stage 1 is. If not, either (a) introduce the stages first, or (b) phrase it without referencing the stage number.

### C. Generic self-deprecation as filler

| Don't | Do |
|---|---|
| "It's something I had to learn the hard way." | "Three days ago, I had a problem." |
| "It took me a while to internalize." | (cut entirely, or replace with the specific moment) |
| "I'm not the smartest person on this." | (cut) |

Self-aware asides should be specific (the Mark Zuckerberg joke). Generic humility is filler.

### D. Passive / corporate openings to sections

| Don't | Do |
|---|---|
| "The pipeline produces three files." | "What we need are three files." |
| "Three datasets are required." | "We need three datasets." |
| "It is important to note…" | (cut) |

Use active voice. Frame in terms of what the reader/we need or want, not what some abstract system does.

### E. Vague punchlines that don't add information

If a sentence summarizes without saying anything new, cut it.

| Don't | Do |
|---|---|
| "Eight is the sweet spot." (right after explaining why we chose 8 — adds nothing) | (cut, the prior sentences already justified the number) |
| "It's the best of both worlds." | (cut, or be specific about what it actually gives you) |
| "It just works." | (cut, or describe what "works" means concretely) |

### F. Stacking adverbial intensifiers

`exactly`, `really`, `actually`, `literally`, `truly`, `simply` — used once for emphasis, fine. Stacked, they weaken the sentence.

| Don't | Do |
|---|---|
| "It's really, actually, literally the simplest solution." | "It's the simplest solution." |
| "We exactly need to actually constrain it." | "We need to constrain it." |

### G. Lists when prose flows

If three items naturally fit a sentence, write a sentence. Reach for bullets when:
- The items are genuinely enumerable (steps, requirements, options)
- The list will be referenced later
- Items are long enough that prose would be unreadable

Default to prose. Bullets are not free.

### H. Section opener lines that summarize what's coming

Do not write a one-line summary at the top of a section that previews its structure:

| Don't | Do |
|---|---|
| "Six steps from clone to a 50MB dataset." | (delete; just start with step 1) |
| "Here's how it works:" | (delete; show how it works) |
| "Three things to check:" | (delete; start the list) |
| "Quick rundown of the parts:" | (delete) |
| "TL;DR: …" | (delete; if it's worth saying, work it into the prose) |

These read like API documentation. The article should drop the reader straight into the content. The header itself is the section's announcement; you don't need a sub-announcement under it.

The exception is the **intro preview list** at the very top of the article (see "Intro preview format" above). That's a deliberate roadmap. Body sections don't need their own roadmaps.

### I. Telegraphic noun-phrase labels

`End state:`, `Result:`, `Outcome:`, `Status:`, `Output:`, `Conclusion:`, `Summary:` — these read as machine-generated section labels stuck onto prose. Replace with natural language:

| Don't | Do |
|---|---|
| "End state: three small files in `data/`." | "What we get: three small files in `data/`." |
| "Result: the cache is now warm." | "The cache is now warm." |
| "Outcome: 80% input savings." | "That saves 80% on input." |

Bold leadins inside a list are fine (`**Length.**`, `**Vocabulary banlist.**`) — those are list-item labels, not summary labels stuck onto a sentence.

### J. Don't repeat what the article already said

Each fact appears once. If the "Append-only writes" section already explains "a crash mid-batch loses one batch, not the run", don't restate it later in the "How to run" section. Trust the reader to remember three sections back.

When auditing a draft, search for repeated key phrases (numbers, specific verbs, named techniques) and cut the second occurrence unless the second one is doing new work.

### K. Cramming warnings into existing paragraphs

When you have a warning, a gotcha, or a "if X then Y" condition, give it its own paragraph. Don't tack it onto the end of a happy-path paragraph:

| Don't (one paragraph) | Do (two paragraphs) |
|---|---|
| "Calls 2 and 3 show `cache_read=2217 cache_create=0`. Same pattern for SFT and DPO (each has its own cache entry). If `cache_read` stays at 0 anywhere, the cache isn't hitting and the full run will cost ~20% more." | "Calls 2 and 3 show `cache_read=2217 cache_create=0`. Same pattern for SFT and DPO (each has its own cache entry).<br><br>If `cache_read` stays at 0 anywhere, the cache isn't hitting and the full run will cost ~20% more." |

The paragraph break is the visual signal that this is a separate thing. Cramming it in means the reader skims past the warning.

### L. Telegraphic verb-chain summaries

Reads like a function docstring, not prose. Imperative-mood verbs strung together with commas, articles dropped, no subject:

| Don't | Do |
|---|---|
| "Read prose, build the tokenizer and trainer, train, save." | "We read the prose file, then we build the tokenizer and the trainer, we start training and we save the result." |
| "Pick topic, build prompt, send, parse, filter, append." | "We pick a topic, build the prompt, send it to the API, parse the response, run it through the filters, and append the survivors to disk." |
| "Compute, store, return." | "It computes the result, stores it in the cache, and returns it to the caller." |

Symptoms to scan for:
- Three-or-more verbs in imperative mood, comma-separated, no connectives
- Articles dropped ("read prose" instead of "read the prose file")
- No subject ("the script", "we", "it")
- Sentence reads like a flowchart caption or a function-name list

Fix: add the subject (`we`, `the script`, `it`), use natural connectives (`then`, `and`), put the articles back (`the`, `a`), and let the sentence flow. A pipeline with five steps doesn't have to be five clauses — group them with conjunctions, and don't be afraid of repeating "we" if it helps the rhythm.

This is a separate anti-pattern from triple-parallel sentences (anti-pattern A). Both are mechanical, but triple-parallel is about the same sentence shape repeating; this is about a single sentence being too compressed to sound human.

### M. Negate-then-affirm rhetorical structures

The pattern "No X, no Y — just Z" (or "Not X, not Y — Z" / "It's not just X, it's Y" / "Forget X, here's Y") is AI/marketing cliché. It defines something by enumerating what it isn't, which sounds rhythmic but signals formulaic prose. The reader has seen this exact cadence on every landing page in the last decade.

| Don't | Do |
|---|---|
| "No model weights, no neural network — just a config block, a vocabulary table, and a list of merge rules." | "tokenizer.json is the entire tokenizer serialized as JSON: a config block, a vocabulary table, and a list of merge rules." |
| "No learned weights, no matrix multiplications — just a vocabulary and a set of merge rules." | "That's the whole tokenizer: a lookup table and a list of merges." |
| "It's not just a tokenizer, it's a deterministic encoding pipeline." | "The tokenizer is deterministic — same input always produces the same IDs." |
| "Not a model, not a network — a lookup table." | "Underneath, it's a lookup table." |

**Why it's bad:** the structure shows up in copywriting and AI-generated content because the cadence sounds confident. But it's pattern-matching, not thinking — readers who've seen it a hundred times learn to mistrust the writer.

**The exception:** real contrast doing real work is fine, as long as the contrast is actually meaningful and the prose isn't bouncing on the negate-negate-affirm rhythm.

| Acceptable | Why |
|---|---|
| "This file looks like a model checkpoint but isn't — the 550KB is just data tables." | Real contrast: addresses an expectation the reader might have. Single negation, not a stacked rhythm. |
| "The cache is doing the work, not the system prompt." | Two contrasting clauses, not a chant. |

When in doubt, lead with what the thing IS, in plain declarative prose. Cut the negations.

### N. Headers without arguments

| Don't | Do |
|---|---|
| `## Background` | `## The default is wrong` |
| `## How it works` | `## Your code is a tree` |
| `## Conclusion` | `## Pick the right tool` |

If the header doesn't make a claim or set up a question, rename it.

### O. Subject-less duration / quantity fragments

When stating how long something takes, how big something is, how many of something there are — write a full sentence with a subject and a verb, not a bare quantity standing alone in its own paragraph.

| Don't | Do |
|---|---|
| "About 3 seconds." | "The smoke test takes about 3 seconds." |
| "About 30 seconds." | "The script should take about 30 seconds to run." |
| "Roughly $90 for the full run." | "The full run costs roughly $90." |
| "Five minutes start to finish." | "The whole pipeline runs in five minutes." |
| "37 MB on disk." | "The output file is 37 MB on disk." |
| "About 10 million parameters in total." | "It has about 10 million parameters in total." |
| "Expected runtime: 18–30 hours." | "The full run takes 18 to 30 hours." |

**Why it's bad:** these read as caption labels stuck onto prose, the way figure annotations or API documentation would. The reader's brain expects a sentence and gets a fragment, which breaks rhythm and makes the writing feel mechanical. Even when the meaning is obvious from context, the missing subject signals "machine-generated" — like reading the schema instead of the article.

**The exception:** bullet-list follow-ups can stay telegraphic per the intro preview format (`- **A small transformer.** ~250 lines of PyTorch.`). Standalone prose paragraphs in the body cannot.

**Symptoms to scan for:**
- Lines that begin with a number or "About X" / "Roughly X" and end with a unit ("seconds", "minutes", "MB", "tokens").
- Lines that begin with "Expected X:" / "Estimated X:" / "Total X:" — these are anti-pattern I (telegraphic labels) AND anti-pattern O at the same time.
- Any one-paragraph sentence that doesn't start with a noun phrase functioning as a subject.

Fix: add the subject (`The script`, `It`, `The whole pipeline`, `Each step`, `The output file`) and the verb (`takes`, `costs`, `runs`, `weighs`, `has`).

## Intro preview format

When the article needs to preview what's coming (a "what we're building" / "this script will have multiple parts" line near the top), use bullets, not packed prose. **Each bullet stays short** — bold WHAT plus at most one short follow-up clause or sentence. Not a full WHY+HOW explanation; the article body is where you justify each part.

Pattern (from the canonical version of `articles/tiny-llm-part-1-data.md`):

```markdown
This script will have multiple parts:

- **A system prompt** that pins Claude's vocabulary.

- **A topic sampler.** The script picks what each batch is about.

- **Three filters** for length, vocabulary, and format.

- **Prompt caching** on the system prompt to reduce cost.

- **Append-only JSONL writes.** In case the API crashes.
```

Rules:
- **Bold the WHAT** (the technique name or component).
- **Follow-up is optional**, and when present it's a single short clause or sentence — telegraphic, not explanatory:
  - relative clause: "that pins Claude's vocabulary"
  - prepositional phrase: "on the system prompt to reduce cost"
  - one short sentence: "The script picks what each batch is about." / "In case the API crashes."
- **Vary the structure** across bullets. Do not write five bullets that all use the same pattern (e.g., "Bold + that + clause" five times in a row).
- **Active subjects** when there is a follow-up sentence: "we", "you", "the script", "they/it" referring to the bolded thing. Avoid passive ("is used", "is created").
- **Blank line between bullets** for breathing room.
- **4–6 bullets** max. More than that and the article is doing too much.
- **Header line is casual and grounded**: "This script will have multiple parts:" or "What we're building:". Not corporate ("Overview:", "Contents:").
- This format is **only for the intro preview**. Body sections use prose with bold leadins or numbered lists, not this short-bullet style.

Avoid:
- Packing the preview into one comma-separated sentence — it reads as inventory.
- Full WHY+HOW prose in each bullet ("…because the model has 8K tokens to spend"). Save that for the body section that covers it.
- Long bullets (over ~15 words on average). The whole preview should scan in 5 seconds.
- Identical structure across all bullets. Mix relative clauses, sentences, and bare phrases.

## Project-specific rules (react-tiny-llm article series)

- The series narrates building a tiny LLM end-to-end, one stage per article.
- Use **"we"** when narrating shared work on this project (it's the natural framing for "we built X"). Switch to **"you"** for advice the reader can apply.
- Each article ends with a one-line teaser for the next stage. Make it specific:
  - Good: "Next: tokenization. We turn the prose corpus into the 8,192-token vocabulary the model will compute on. That's where you find out 'useState' isn't one token — it's two."
  - Bad: "In the next article, we'll cover tokenization."
- Reference the actual files (`prose.jsonl`, `gen_filters.py`) by name when relevant. The series is a real codebase.
- Keep stage numbers consistent with the README pipeline:
  - Stage 0: data generation
  - Stage 1: tokenizer
  - Stage 2: pretraining
  - Stage 3: SFT
  - Stage 4: DPO
  - Stage 5: chat/inference
- For this series the user requested **no code blocks** in the prose-focused articles — focus on what we did, why, and what patterns we used. Code is for the implementation; the article explains the thinking.

## When editing existing prose

Before reading the full draft, scan for the anti-patterns:
1. **Triple-parallel constructions.** Anywhere you see three short sentences in a row with the same structure (`No X. No Y. No Z.` / `X is too Y. X is too Y.` / `They don't X. They don't Y.`), flag and rewrite.
2. **Orphaned references.** Any mention of `Stage N`, a file name, a function name, or a concept that hasn't been introduced earlier in the article.
3. **Vague magnitudes.** "Many", "several", "various", "numerous", "much" — replace with a specific number or cut.
4. **Filler intensifiers.** `really`, `actually`, `literally`, `simply` stacked or unmotivated.
5. **Section opener summary lines.** "Six steps from X to Y", "Here's how it works", "Three things to check", "TL;DR" — delete. The article should just start with the content.
6. **Telegraphic noun-phrase labels.** `End state:`, `Result:`, `Outcome:`, `Status:`, `Summary:` glued onto prose — rewrite as natural language ("What we get", "That saves", just stating the thing).
7. **Repeated content.** Each fact, number, and key phrase appears once in the article. If you already said "a crash loses one batch, not the run", don't say it again in a later section.
8. **Crammed warnings.** Any warning or "if X then Y" condition tacked onto the end of a happy-path paragraph — break it out into its own paragraph for visual emphasis.
9. **Telegraphic verb chains.** Any sentence that reads like a function docstring (`Read prose, build trainer, train, save.`) — rewrite as natural prose with subjects, connectives, and articles.
10. **Negate-then-affirm cadence.** Any "No X, no Y — just Z" or "Not X, not Y — Z" or "It's not just X, it's Y" — AI/marketing cliché. Lead with what the thing IS in declarative prose; cut the negations.
11. **Subject-less duration / quantity fragments.** Any standalone paragraph that's just a number plus a unit (`About 3 seconds.` / `Roughly $90.` / `37 MB on disk.` / `Expected runtime: 18–30 hours.`) — add a subject and verb so it reads like a sentence instead of a caption (`The script takes about 3 seconds.`).
12. **The closing line.** Is it short? Does it call back to the opener? Does it resolve the tension?
13. **Each header.** Does it state a claim, or is it just a topic?

Apply fixes and explain in the commit message what changed and why.

## Pre-commit self-check

Before committing any new prose, ask:
- Did I write a "summary at the top of a section" line that doesn't earn its place? (Cut it.)
- Did I use a `Result:` or `Status:` or `End state:` label? (Rewrite as prose.)
- Did I repeat a fact from earlier in the article? (Cut the second mention.)
- Did I cram a warning into the end of a paragraph instead of giving it its own line? (Split.)
- Did I write a verb-chain summary like `Read X, build Y, train, save`? (Add subjects + connectives + articles, let it flow.)
- Did I write `No X, no Y — just Z` or anything like it? (Cut the negations; lead with what it IS.)
- Did I write a bare quantity fragment like `About 3 seconds.` or `Expected runtime: 24 hours.`? (Add a subject and verb: "The script takes about 3 seconds.")
- Could a robot have written this sentence? (Rewrite in human voice.)

## Calibration: what success looks like

A successful article passes this read-aloud test:
- The opener makes the reader want to keep reading
- Each header earns its place
- No sentence-rhythm tic repeats more than twice
- Every abstract claim has a number or a story attached
- The closing line could be tweeted on its own

When in doubt, compare against `docs/examples/sse-vs-websockets.md` and `docs/examples/name-your-effects.md` — those are the canonical voice references for this skill.
