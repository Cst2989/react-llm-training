import torch
import torch.nn.functional as F

from chat_utils import top_p_filter
from chat_utils import stream_generate


class _CountingModel(torch.nn.Module):
    """Toy model: at each position t, predicts (input[t] + 1) % V."""
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.cfg = type("C", (), {"context_length": 32})()
        self._dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        logits = torch.full((B, T, self.vocab_size), -10.0)
        for b in range(B):
            for t in range(T):
                logits[b, t, (x[b, t].item() + 1) % self.vocab_size] = 10.0
        return logits


class _TinyTokenizer:
    """Stand-in for the HuggingFace tokenizer with the surface area
    stream_generate needs: encode().ids, decode(list[int]), token_to_id(str)."""
    def __init__(self):
        self._vocab = {f"t{i}": i for i in range(20)}
        self._vocab["<bos>"] = 20
        self._vocab["<eos>"] = 21

    def token_to_id(self, name: str) -> int:
        return self._vocab[name]

    def encode(self, text: str):
        ids = [self._vocab[w] for w in text.split() if w in self._vocab]
        return type("E", (), {"ids": ids})()

    def decode(self, ids: list[int]) -> str:
        rev = {v: k for k, v in self._vocab.items()}
        return " ".join(rev.get(i, "?") for i in ids)


def test_stream_generate_yields_strings():
    model = _CountingModel(vocab_size=22)
    tok = _TinyTokenizer()
    chunks = list(stream_generate(
        model, tok, prompt="t0",
        max_new_tokens=5,
        temperature=1.0, top_k=1, top_p=1.0,
        eos_id=tok.token_to_id("<eos>"),
        device="cpu",
    ))
    for c in chunks:
        assert isinstance(c, str)
    assert len("".join(chunks)) > 0


def test_stream_generate_stops_on_eos():
    """If the toy model is forced to always pick eos, stream_generate stops
    immediately (no text is yielded)."""
    V = 22
    eos = 21

    class _AlwaysEosModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = type("C", (), {"context_length": 32})()
            self._dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            B, T = x.shape
            logits = torch.full((B, T, V), -10.0)
            logits[..., eos] = 100.0
            return logits

    tok = _TinyTokenizer()
    chunks = list(stream_generate(
        _AlwaysEosModel(), tok, prompt="t0",
        max_new_tokens=50,
        temperature=1.0, top_k=1, top_p=1.0,
        eos_id=eos,
        device="cpu",
    ))
    accumulated = "".join(chunks)
    assert "<eos>" not in accumulated


def test_top_p_uniform_distribution_keeps_almost_everything():
    """When all tokens are equally likely, top_p=0.9 keeps tokens whose
    cumulative probability is below 0.9 plus the first one that crosses."""
    V = 10
    logits = torch.zeros(1, V)  # uniform
    out = top_p_filter(logits.clone(), top_p=0.9)
    n_kept = (out[0] > float("-inf")).sum().item()
    # With uniform 10-token distribution (each prob = 0.1), 9 tokens fit
    # before cumulative crosses 0.9.
    assert n_kept == 9


def test_top_p_dominant_token_keeps_only_one():
    """When one token has overwhelming probability, top_p=0.9 keeps just it."""
    V = 10
    logits = torch.full((1, V), -100.0)
    logits[0, 3] = 100.0  # token 3 has near-1 probability
    out = top_p_filter(logits.clone(), top_p=0.9)
    n_kept = (out[0] > float("-inf")).sum().item()
    assert n_kept == 1
    assert out[0, 3].item() > float("-inf")


def test_top_p_passthrough_when_p_is_one():
    """top_p=1.0 should keep every token (nothing filtered)."""
    V = 8
    logits = torch.randn(1, V)
    out = top_p_filter(logits.clone(), top_p=1.0)
    assert (out > float("-inf")).all().item()
