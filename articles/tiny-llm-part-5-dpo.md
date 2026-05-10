---
title: "Building a tiny LLM, part 5: showing it which answer is better"
excerpt: "How direct preference optimization fixes the answers an SFT-tuned model gets wrong, in 17 training steps and 5 minutes of laptop runtime."
publishDate: 2026-05-09
image: '~/assets/images/articles/tiny-llm-dpo.png'
category: 'Machine Learning'
readTime: '7 min read'
tags: ['LLM', 'Machine Learning', 'DPO', 'Fine-tuning', 'RLHF', 'PyTorch']
---

At the end of part 4 we had `checkpoints/sft_best.pt`. 

It produces React Q&A answers in the right format every time. Ask it `What is useEffect?` and you get back something that starts with `useEffect is a React hook that...` and runs for two or three sentences in the right shape.

The problem is that the answers are not always right.

Asked `How do I prevent unnecessary re-renders?` near the end of yesterday's SFT run, our model started talking about `useState`. Asked `When should I use useMemo?`, it produced an answer with the right structure but with several technical claims that were slightly off. 

The format was perfect but the content was a coin flip.

This is the gap **direct preference optimization** — DPO for short — closes. We give the model 2,500 preference triples from `data/dpo.jsonl`. Each triple has a prompt, a "chosen" answer (a good one), and a "rejected" answer (a plausibly bad one). The training nudges the model to assign higher probability to the chosen answer than to the rejected one, for every prompt we show it.

The training is short — about 5 minutes on a laptop, 17 optimizer steps total. We end with `checkpoints/dpo_best.pt`, the final trained model in this series.

This is part 5 of a 5-part series. The conceptually new pieces of this stage are concentrated in two places: the use of two models in memory at the same time (one being trained, one frozen), and the loss function that compares them.

This stage has multiple parts:

- **Two copies of the model** in memory at the same time, doing different jobs.

- **A loss function** that measures preference rather than next-token accuracy.

- **2,500 preference triples** from `data/dpo.jsonl`, split 90/10 into train and validation.

- **One epoch of training**, ~17 optimizer steps, about 5 minutes.

- **A final artifact** called `checkpoints/dpo_best.pt`, the model Stage 5 will load for inference.

## Two copies of the model, one being trained

DPO has a single mechanic that is genuinely different from everything we've done so far: it keeps two copies of the model in memory at the same time.

The first copy is called the **policy**. It starts from `sft_best.pt` and updates during training. This is the version that will eventually become `dpo_best.pt`.

The second copy is called the **reference**. It also starts from `sft_best.pt`, but it never updates. Its weights are frozen, and PyTorch is told not to bother computing gradients for it. The reference exists to anchor the training: without it, the policy could push probabilities arbitrarily, and there would be nothing stopping it from drifting into a region of weight space where the loss looks great but the actual generations are nonsense.

The whole training procedure is then:

1. Both copies see the same preference triple.
2. Both copies compute, for every response (chosen and rejected), how likely the response is under their own weights.
3. The loss compares the policy's likelihoods to the reference's likelihoods. Concretely: it pushes the policy to assign more probability to chosen responses than the reference does, and less probability to rejected responses than the reference does.
4. Only the policy gets updated. The reference is read-only.

At step 0, before any training has happened, the two copies are identical — both are exact copies of `sft_best.pt`. The "preference" of the policy matches the reference's preference exactly, and the loss is at its starting value. This starting value is `ln(2) ≈ 0.693`, which is the cross-entropy of a fair coin. As soon as the policy starts moving away from the reference in the direction the loss rewards, that number drops.

Memory-wise, two 10-million-parameter models means roughly twice the parameter count to track in RAM. We mitigate this by running the reference's forward pass inside a `torch.no_grad()` block, which tells PyTorch not to allocate gradient buffers for those computations. The actual memory hit ends up closer to 1.3x SFT, not 2x.

## The loss measures preference, not accuracy

In SFT, we computed how likely the answer was under the model and treated lower likelihood as worse. The loss was a measure of accuracy: did the model predict the right next token at every position?

DPO is doing something different. It does not care about the absolute likelihood of the chosen answer; it cares about the gap between the policy's likelihood and the reference's likelihood, and how that gap differs between chosen and rejected.

Concretely, for each preference triple in a batch, we compute four numbers:

```
policy_chosen_logp      = log P(chosen   | prompt) under the policy
reference_chosen_logp   = log P(chosen   | prompt) under the reference
policy_rejected_logp    = log P(rejected | prompt) under the policy
reference_rejected_logp = log P(rejected | prompt) under the reference
```

The two ratios that matter are:

```
chosen_logratio   = policy_chosen_logp   - reference_chosen_logp
rejected_logratio = policy_rejected_logp - reference_rejected_logp
```

The first one tells us how much MORE the policy prefers the chosen answer compared to the reference. The second one tells us how much MORE the policy prefers the rejected answer compared to the reference. We want the first to grow positive and the second to grow negative. The difference between them is the **margin**:

```
margin = chosen_logratio - rejected_logratio
```

A positive, growing margin means the policy is moving away from the reference in exactly the direction we want — toward the chosen answers and away from the rejected ones. The actual DPO loss is a smooth function of this margin (specifically, `-log(sigmoid(beta * margin))` averaged across the batch), and minimizing it is the same as maximizing the margin.

The `beta` parameter (set to `0.1` for our run) controls how aggressively the policy can drift away from the reference. Higher beta keeps the policy close to where it started; lower beta lets it move more freely. Too low and the policy can find degenerate shortcuts that grow the margin without producing better outputs. The DPO paper's default of `0.1` is the standard choice.

The masking principle from SFT carries over: the four log-probabilities above are sums over the response tokens only, not the prompt tokens. We don't grade the model on its likelihood of producing the question, since the question is something we typed in.

## Watching it learn the preference

The script prints a status line every two steps, an evaluation block every five steps, and a forced final evaluation when the loop ends. The interesting columns are `loss`, `margin`, and `reward_acc` (the fraction of the validation batch where margin is positive — meaning the policy correctly preferred chosen over rejected on that example).

Here is what our actual run looked like, from start to finish:

```
step  0   loss 0.6931  margin -0.0000  reward_acc 0.25
step  5   loss 0.6715  margin +0.4394  reward_acc 0.99   ← first eval
step 10   loss 0.6149  margin +1.6574  reward_acc 0.99
step 15   loss 0.5407  margin +3.4649  reward_acc 0.99
step 16   loss 0.5197  margin +4.0184  reward_acc 0.99   ← final
```

That is exactly the shape DPO is supposed to produce. The loss starts at `ln(2) ≈ 0.6931` because the policy and reference are identical at step 0. As the policy starts moving, the loss drops smoothly and the margin grows from zero to about four. By the very first evaluation at step 5, the policy is already making the correct preference on 99% of the validation pairs, and it stays there for the rest of the run.

(The `reward_acc` of `0.25` at step 0 looks weird, but it is a measurement artifact: when the policy and reference are identical, every margin is exactly zero, and our `> 0` check counts ties as misses. In a tied 8-element batch this can land anywhere from 0 to 1 by floating-point noise. The number is meaningless until the policy actually starts moving.)

The qualitative signal — what the model produces when asked the same question — is more interesting than the numbers. Comparing the SFT model from yesterday to the DPO model on the same Q&A prompts:

**Asked `When should I use useMemo?`:**

| Stage | Answer |
|---|---|
| SFT (val_loss 1.85) | "Use useMemo when the calculation is fast, or when the result is a large object or array..." (right shape, mixed accuracy) |
| **DPO (val_loss 0.52)** | **"Use useMemo when you want to remember something that only depends on its inputs. If the dependencies have not changed, the calculation does not run again..." (right shape, accurate, direct)** |

The DPO improvements are usually subtle. The model that comes out the other side has slightly cleaner, more direct answers, with fewer mentions of class components and legacy lifecycle methods, and less hedging. It is not a different model — it is the SFT model nudged in a particular direction.

## How to run this yourself

**1. Make sure the SFT checkpoint exists.**

```bash
ls -la checkpoints/sft_best.pt
```

If the file is missing, run Stage 4 first. DPO loads it twice — once as the starting point for the policy, once as the frozen reference — and will fail loudly if it cannot find it.

**2. Run the smoke test first.**

```bash
source .venv/bin/activate
pytest tests/test_dpo_smoke.py -v -s
```

The smoke test should take about 5 seconds. It trains a tiny version of the architecture on a tiny synthetic preference dataset and asserts that the margin grows by at least 0.5 over a couple of dozen steps. If the smoke test fails, fix whatever broke before going further.

**3. Kick off the real run.**

```bash
python -u 4_dpo.py 2>&1 | tee /tmp/dpo.log
```

The whole run takes about 5 minutes on an M-series Mac. The `-u` flag forces unbuffered output so the log file fills as the run progresses, instead of all at once when the buffer flushes.

**4. Read the diagnostics as they come in.**

Every two steps the script prints `loss`, `margin`, and `reward_acc`. The healthy progression is loss dropping below `ln(2) ≈ 0.693`, margin growing positive, and reward_acc climbing above 0.5 within the first few evaluation cycles. If margin shoots up dramatically while sample completions become garbage, the policy has found a degenerate shortcut — stop the run and lower the learning rate or raise `dpo_beta`.

**5. Check the artifact when the run completes.**

```bash
python -c "
import torch
ckpt = torch.load('checkpoints/dpo_best.pt', map_location='cpu', weights_only=False)
print('best step:', ckpt['step'])
print('best val_loss:', ckpt['best_val_loss'])
print('reference:', ckpt['reference_checkpoint'])
"
```

A healthy run lands `best_val_loss` somewhere below `ln(2) ≈ 0.693`. Our actual run finished with `best_val_loss = 0.5197` at step 16. The `reference_checkpoint` field documents which model was the frozen reference — useful when you come back to this in a few months and want to remember the lineage.

---

PS: the technique that ChatGPT is famous for is **RLHF** — reinforcement learning from human feedback. It uses the same preference-pair data that DPO uses, but it does the training in three separate steps: train a separate "reward model" on the preference data, then run a reinforcement-learning algorithm (PPO, usually) using that reward model as the optimization target, and then carefully tune everything to prevent the policy from gaming the reward model. The whole setup is a substantial engineering project on its own. DPO collapses all three steps into a single supervised loss with no reward model and no reinforcement learning. The math falls out of the same Bradley-Terry preference model RLHF uses, but rearranged so the policy itself implicitly defines the reward. For our scale, DPO is the right choice. It produces equivalent results in published comparisons, and it trains in 5 minutes instead of a week.

Next: chat. Stage 5 is the smallest stage of the series — a hundred lines of Python that load `dpo_best.pt`, accept a question on stdin, and print an answer. No training. No new techniques. Just inference. That's where we sit down with the model we built and actually ask it React questions.
