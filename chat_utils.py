"""Stage 5 inference utilities: nucleus sampling, streaming generation,
checkpoint loading for chat. Shared by the web server and tests.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Mask out logits whose cumulative softmax falls outside the top_p.

    logits: (B, V) - last-position logits for each sequence in the batch.
    top_p:  float in (0, 1].

    Returns a copy of logits with positions outside the nucleus set to -inf.
    """
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    # Remove tokens whose cumulative probability exceeds top_p. Shift the
    # mask right by one so we always keep the first token that crosses the
    # threshold (this also guarantees the highest-probability token survives).
    cutoff = cum_probs > top_p
    cutoff[..., 1:] = cutoff[..., :-1].clone()
    cutoff[..., 0] = False
    sorted_logits = sorted_logits.masked_fill(cutoff, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(dim=-1, index=sorted_idx, src=sorted_logits)
    return out


@torch.no_grad()
def stream_generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    eos_id: int,
    device: str,
):
    """Yield decoded string chunks one token at a time.

    Stops when the model samples eos_id or after max_new_tokens. Each yielded
    chunk is the new substring of the decoded response since the previous
    yield.
    """
    model.eval()
    bos_id = tokenizer.token_to_id("<bos>")
    prompt_ids = tokenizer.encode(prompt).ids
    input_ids = torch.tensor([[bos_id] + prompt_ids], dtype=torch.int64, device=device)

    context_len = model.cfg.context_length
    response_ids: list[int] = []
    last_decoded = ""

    for _ in range(max_new_tokens):
        x = input_ids[:, -context_len:]
        logits = model(x)[:, -1, :] / max(temperature, 1e-8)

        if top_k > 0:
            v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

        logits = top_p_filter(logits, top_p)

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        next_id_int = next_id.item()

        if next_id_int == eos_id:
            break

        response_ids.append(next_id_int)
        input_ids = torch.cat([input_ids, next_id], dim=1)

        full_decoded = tokenizer.decode(response_ids)
        if len(full_decoded) > len(last_decoded):
            new_chunk = full_decoded[len(last_decoded):]
            last_decoded = full_decoded
            yield new_chunk


def load_for_chat(checkpoint_path: str, device: str):
    """Load any base/sft/dpo checkpoint and return (model, tokenizer, config).

    All three checkpoint formats share the architecture and I/O fields we
    need; SFTConfig and DPOConfig add extra training-only knobs (epochs,
    dpo_beta, etc.) that PretrainConfig doesn't accept. We filter the
    config dict down to PretrainConfig's known fields before constructing.
    """
    import dataclasses

    from tokenizers import Tokenizer
    from model import Transformer
    from pretrain_config import PretrainConfig

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    raw_config = ckpt["config"]
    pretrain_fields = {f.name for f in dataclasses.fields(PretrainConfig)}
    filtered = {k: v for k, v in raw_config.items() if k in pretrain_fields}
    config = PretrainConfig(**filtered)

    model = Transformer(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    tokenizer = Tokenizer.from_file(ckpt["tokenizer_path"])
    return model, tokenizer, config
