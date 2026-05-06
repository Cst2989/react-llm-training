# Runbook — Stage 0: Data Generation

How to run `0_generate_data.py` against the real Anthropic API. Stage 0 produces the three datasets (`prose.jsonl`, `sft.jsonl`, `dpo.jsonl`) that downstream stages consume.

## 1. Set the key and activate the venv

```bash
cd /Users/dan.neciu/projects/react-llm
source .venv/bin/activate
export ANTHROPIC_API_KEY="sk-ant-..."
```

## 2. Run a tiny smoke first (~few cents)

Verifies the wiring works against a real API before committing to the full run.

```bash
python 0_generate_data.py --prose-target 30 --sft-target 10 --dpo-target 5 --max-concurrency 2
```

You should see progress prints like `prose: 5/30 written, 0 rejected so far` and end with three files in `data/`:

```bash
head -3 data/prose.jsonl
head -3 data/sft.jsonl
head -3 data/dpo.jsonl
```

Eyeball the content — paragraphs should be 2-5 sentences in present tense, no markdown, no banlisted words. If quality looks bad, the system prompts in `gen_prompts.py` are the only thing to tune.

## 3. Verify prompt caching is hitting (optional but strongly recommended before the full run)

Confirms the cache is actually being read. Add this to `gen_api.py` right after `response = await self.client.messages.create(...)` (around line 71):

```python
print(f"  cache_read={response.usage.cache_read_input_tokens} "
      f"cache_create={response.usage.cache_creation_input_tokens} "
      f"input={response.usage.input_tokens}")
```

Re-run the smoke. The **first** call should show `cache_create > 0`, `cache_read = 0`. The **second-and-onward** calls should show `cache_read > 0` (typically a couple thousand tokens — the system prompt) and small `input_tokens` (just the user message).

If `cache_read` stays zero across calls, the cache is being invalidated — stop and debug before paying for the full run. Most likely cause is a silent invalidator in the system prompt (e.g., a timestamp), but ours is a static constant so this should just work.

When it's confirmed, revert the print: `git restore gen_api.py`.

## 4. Run the full thing (~$80-100, ~4-8 hours)

```bash
python 0_generate_data.py
```

This generates the design's full target counts: 100K paragraphs, 8K SFT pairs, 2.5K DPO triples. Default concurrency is 8 in-flight calls. It's safe to background it (`nohup ... &` or just leave the terminal open).

**Resume after a crash:** just rerun `python 0_generate_data.py`. It counts existing records and continues. Append-only writes mean a crash loses at most one batch.

## Useful flags

| Flag | Purpose |
|---|---|
| `--prose-target N` `--sft-target N` `--dpo-target N` | Override targets (use small values for testing) |
| `--skip-prose` `--skip-sft` `--skip-dpo` | Skip a stage; useful for resuming only one |
| `--max-concurrency N` | Default 8; lower if you hit rate limits |
| `--model claude-opus-4-7` | Override the default Sonnet 4.6 |
| `--no-shuffle` | Skip the final shuffle (debugging only) |
| `--seed 42` | Reproducibility seed (default 42) |

## What you get when it's done

```
data/prose.jsonl   ~40MB, 100K paragraphs    → Stage 1 (tokenizer) reads this
data/sft.jsonl     ~5MB,  8K Q&A pairs       → Stage 3 (SFT) reads this
data/dpo.jsonl     ~2MB,  2.5K triples       → Stage 4 (DPO) reads this
```

Each file is shuffled at the end (with seeds 42 / 43 / 44) so topic clustering doesn't bias training.
