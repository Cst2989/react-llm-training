---
title: "Building a tiny LLM, part 4: teaching it the Q&A format"
excerpt: "How supervised fine-tuning turns a next-token predictor that rambles about React into something you can actually ask a question."
publishDate: 2026-05-09
image: '~/assets/images/articles/tiny-llm-sft.png'
category: 'Machine Learning'
readTime: '7 min read'
tags: ['LLM', 'Machine Learning', 'SFT', 'Fine-tuning', 'PyTorch']
---

At the end of part 3 we had `checkpoints/base_best.pt`, a 10-million-parameter transformer that knows how to produce React prose. Type `useEffect is a React hook that` and it continues with three coherent paragraphs about hooks, components, and lifecycles.

Now type `Q: What is useEffect?` and watch what happens.

It might continue with `Q: What is useState? Q: What are props?` — a string of more questions. It might produce a paragraph that has nothing to do with the question at all. The base model has never seen a question-and-answer format. As far as it knows, `Q:` is just two characters that sometimes appear in prose, with no special meaning.

The fix for this is a technique called **supervised fine-tuning**, SFT for short. 

We take the same model we already trained, show it 8,000 example Q&A pairs from `data/sft.jsonl`, and let it learn the format. The training is short — about 5 minutes on a laptop, compared to yesterday's 24-hour pretraining run — but the change in behavior is dramatic. 

We end with a new artifact called `checkpoints/sft_best.pt`, which is the same model with the same architecture but with weights that respond in the right shape when you ask it something.

This is part 4 of a 5-part series. The interesting bits of this stage are concentrated in two places: the change to how we compute the loss (which is the whole reason SFT works), and a handful of small adjustments to the training setup that come along with fine-tuning a model instead of training one from scratch.

## The trick is to only grade the answer

In pretraining, every token in every training window contributed to the loss. The model saw a sequence like `useState is a React hook` and was graded on how well it predicted each next token: `is` after `useState`, `a` after `is`, `React` after `a`, and so on. Every position in the sequence counted.

In SFT, that grading rule no longer makes sense.

Each record in `data/sft.jsonl` is a Q&A pair. They look like this:

```json
{
  "prompt": "Q: What happens if I pass an empty dependency array to useCallback?\nA:",
  "response": " React stores the function once after the first render and never replaces it..."
}
```

Internally, we glue the prompt and the response together into one long token sequence with a `<bos>` at the start and an `<eos>` at the end:

```
<bos> Q: ... empty dependency array to useCallback? \nA: React stores the function once ... <eos>
```

The question is text we typed in. The model conditions on the question and produces the answer. 

We do not want the model graded on predicting the question — predicting `What is useEffect` correctly does not mean anything, because we already gave the model that text as input. What we want is for the model to be graded only on the answer it produces in response to the question.

The way we do this is with a **loss mask**. 

The mask is a parallel array of zeros and ones, the same length as the token sequence. A `1` at a given position means "grade the model on its prediction at this position." A `0` means "skip this position; don't count it." 

Lined up with the actual tokens, the layout looks like this:

```
tokens:  <bos>  Q  :  What  is  useEffect  ?  \n  A  :  React  is  a  hook  <eos>
mask:      0    0  0    0    0      0      0   0  0  0    1    1  1   1      1
```

The model still does a full forward pass over the entire sequence, and it still produces a prediction at every position. The mask only affects how we compute the loss at the end. We multiply every per-token cross-entropy by the mask, then average across only the positions where the mask is `1`. The question tokens get computed and immediately ignored. 


In code, the masked cross-entropy is a small helper function:

```python
def masked_cross_entropy(logits, targets, mask):
    per_token = F.cross_entropy(
        logits.view(-1, V),
        targets.view(-1),
        reduction="none",
    )
    flat_mask = mask.view(-1).float()
    return (per_token * flat_mask).sum() / flat_mask.sum()
```

That handful of lines is the entire conceptual difference between pretraining and SFT.

## A few small adjustments to the training setup

The architecture, the tokenizer, and the shape of the model are all identical to Stage 2. Same `model.py`, same forward pass, same parameters. We are not building a new model; we are nudging the one we already have. But three other things in the training setup do change.

**The starting weights come from `base_best.pt`, but the optimizer state does not.** When the script starts up, it loads the model weights from yesterday's pretraining checkpoint and then builds a fresh AdamW optimizer from scratch. We deliberately leave the saved optimizer state alone. The reason is that AdamW maintains running averages of recent gradients to adapt the per-parameter learning rate over time, and those averages are tuned for the loss landscape the optimizer was just navigating. SFT has a completely different loss landscape (different data, masked loss, smaller LR), and reusing the pretraining averages would either slow training down or destabilize it. The model has the right starting weights; the optimizer has a clean slate.

**The learning rate is ten times smaller.** Pretraining used `3e-4`. SFT uses `3e-5`. The reason is that the base model already has a useful set of weights from 24 hours of pretraining. We do not want to take big optimizer steps that throw those weights into a different region of the loss surface — we want to nudge them, slightly, toward producing answers in the right format. A higher LR would wreck the pretrained representations; a much lower one would fail to move the model far enough to learn the new format.

**We train in epochs instead of fixed steps.** Pretraining ran for 50,000 steps because the dataset was so large that one full pass would have taken too long. SFT does the opposite: with only 8,000 records, we can iterate over the entire dataset multiple times. We run three full passes — that's about 168 optimizer steps total, around 5 minutes of training on an M-series Mac. The script shuffles the records once at the start of each epoch and then slices the shuffled list into batches.

Three is a heuristic, not a hard limit. Past three epochs the model often starts memorizing exact phrases from the training set instead of learning the general format. The script saves a separate `sft_best.pt` checkpoint every time validation loss hits a new minimum, so even if the run goes a bit too long, the best version of the model is preserved on disk.

## Watching it learn the format

The training loop is otherwise identical to Stage 2. Every 10 steps the script prints the current loss and learning rate; every 25 steps it pauses, runs a validation pass, and asks the model to answer three fixed Q&A prompts:

```python
SAMPLE_QA_PROMPTS = [
    "Q: What is useEffect?\nA:",
    "Q: How do I prevent unnecessary re-renders?\nA:",
    "Q: When should I use useMemo?\nA:",
]
```

Reading those completions is the qualitative signal we care most about. Here is how the answer to `Q: What is useEffect?` evolved across the actual run we did:

```
step 25:   "useEffect that sets up a WebSocket connection, and the cleanup
           function should close it. Without a cleanup, the connection stays
           open..."
           (prose-shaped, but rambling — does not directly answer the question)

step 100:  "useLayoutEffect runs code after the browser has painted the screen,
           so it does not block the paint..."
           (right shape, wrong topic — talks about useLayoutEffect instead)

step 150:  "useEffect is a React hook that lets you synchronize a component
           with an external system after it renders. You pass a function that
           returns the code to store, and React calls it after every render
           where the dependencies changed."
           (correct format, on-topic, technically mostly accurate)
```

The change happens fast. Within the first hundred steps the model is producing in-shape answers; by the last eval at step 150 the answer is clean, on-topic, and starts with the noun phrase we trained for. The base model already knows React vocabulary; SFT just teaches it the answer-shaped output. The format is learned much faster than the content.

The numerical loss tells a similar story but is less informative on its own. The masked validation loss in our run started at 2.99 and dropped to **1.85** by step 150 (epoch 2 of 3). The training loss dropped from 3.69 to 1.68 over the same window. The design plan estimated we'd land somewhere in the 1.0 to 1.5 range, which turned out to be optimistic — the validation loss was still dropping when we hit the end of epoch 3, but our 3-epoch budget caps the run before we risk overfitting on this small dataset.

If, on your run, training loss keeps dropping while validation loss starts climbing, or if sample completions start looking like verbatim copies of training-set phrases, the model has begun to overfit and you should stop the run. The version of the model on disk in `sft_best.pt` will already be the best one, regardless of when you cut the run short.

## How to run this yourself

**1. Make sure the base checkpoint exists.**

```bash
ls -la checkpoints/base_best.pt
```

If the file is missing, run Stage 2 first. SFT loads it as the starting point and will fail loudly if it cannot find it.

**2. Run the smoke test first.**

```bash
source .venv/bin/activate
pytest tests/test_sft_smoke.py -v -s
```

The smoke test should take about 5 seconds. It trains a tiny version of the architecture on a tiny synthetic Q&A corpus and asserts that the masked loss drops by at least 0.5 over a couple of epochs. If the smoke test fails, fix whatever broke before going further.

**3. Kick off the real run.**

```bash
python -u 3_sft.py 2>&1 | tee /tmp/sft.log
```

The whole run takes about 5 minutes on an M-series Mac. The `-u` flag forces unbuffered output so the log file fills as the run progresses, instead of all at once when the buffer flushes.

**4. Read the samples as they come in.**

Every 25 steps the script prints three sample completions. By around step 100 or 125 they should look like clean, in-format answers — a short noun phrase or verb at the start, two to four sentences, ending with a sensible terminator. If they do not, something is off in the data or the masking, and continuing the run will not fix it.

**5. Check the artifact when the run completes.**

```bash
python -c "
import torch
ckpt = torch.load('checkpoints/sft_best.pt', map_location='cpu', weights_only=False)
print('best step:', ckpt['step'])
print('best epoch:', ckpt['epoch'])
print('best val_loss:', ckpt['best_val_loss'])
"
```

A healthy run lands `best_val_loss` somewhere in the 1.7 to 2.0 range. Our actual run finished with `best_val_loss = 1.8484` at step 150 (epoch 2). Sample completions near the end of the log should be coherent React Q&A answers, in the right format, starting from any of the three test prompts.

---

PS: why not just stick a few example Q&A pairs at the front of every prompt and hope the base model picks up the pattern? That trick (called "few-shot prompting") works passably on big frontier models like Claude or GPT-4. It does not work on a 10-million-parameter base model, because the base model's pattern-matching capacity is already fully spent on learning React vocabulary and grammar. There is nothing left over for "infer the Q&A format from a few examples." Fine-tuning is the right tool at this scale; few-shot prompting is the right tool when the base model is much larger.

One thing worth flagging before moving on: the model we ended up with answers in the right format every time, but it does not always answer the right question. Asked `How do I prevent unnecessary re-renders?` near the end of the run, our model started talking about `useState` instead of `React.memo`. Asked `When should I use useMemo?`, it gave an answer with the right shape but with several technical claims that were slightly off. SFT teaches **format**, not **correctness**. That's the line between this stage and the next one.

Next: DPO. We take `sft_best.pt`, load 2,500 preference triples from `data/dpo.jsonl` (each one is a question, a chosen answer, and a rejected answer), and train the model to push probability away from the rejected answers and toward the chosen ones. That's where the model stops just answering in the right format and starts answering correctly more often.
