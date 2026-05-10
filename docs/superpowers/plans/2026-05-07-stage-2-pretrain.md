# Stage 2: Pretraining Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a ~10M-parameter decoder-only transformer on `data/prose.jsonl` using the tokenizer from Stage 1, save the best checkpoint to `checkpoints/base_best.pt`. The trained model produces coherent React-flavored prose given a starter prompt.

**Architecture:** Modern small-LLM stack (matches Llama 3 / Mistral / Qwen choices): pre-norm with RMSNorm, RoPE on Q/K, SwiGLU FFN, tied input/output embeddings, GPT-2-style init. AdamW + cosine LR with warmup, gradient clipping, gradient accumulation for effective batch 128. MPS-aware: float32 only, NaN watchdog, frequent checkpointing. Pretraining-specific helpers (optimizer setup, LR schedule, sampling, checkpoint I/O) live in `pretrain_utils.py`; the architecture lives in shared `model.py`; data pipeline in shared `data_utils.py`. The entrypoint `2_pretrain.py` is argparse + orchestration only.

**Tech Stack:** Python 3.11, PyTorch (CPU/MPS), the existing `tokenizers` library, pytest. No HuggingFace transformers — we build the model from PyTorch primitives.

---

## File Structure

| File | Purpose |
|---|---|
| `model.py` | Transformer architecture (RMSNorm, RoPE, Attention, FFN, Block, Model). Importable. **Shared with Stages 3, 4, 5** per the README. |
| `data_utils.py` | Encoding prose to a token tensor, train/val split, `get_batch` sampler. Importable. **Shared with Stage 3** per the README. |
| `pretrain_utils.py` | Pretrain-specific helpers: optimizer setup, cosine LR schedule, sampling for generation, NaN watchdog, checkpoint save/load, train/eval step functions. Importable. |
| `2_pretrain.py` | Argparse + orchestration. Calls helpers from the three importable modules. Cannot be imported (leading digit). |
| `tests/test_model.py` | Unit tests for `model.py` components. |
| `tests/test_data_utils.py` | Unit tests for the data pipeline. |
| `tests/test_pretrain_utils.py` | Unit tests for optimizer / scheduler / sampling / checkpoint helpers. |
| `tests/test_pretrain_smoke.py` | End-to-end smoke: tiny model + tiny corpus + ~100 steps, asserts loss drops below initial. |
| `data/prose_tokens.pt` | Cached encoded train tokens (skipped on re-runs). Gitignored under `data/*.pt`. |
| `data/val_tokens.pt` | Cached encoded validation tokens. |
| `checkpoints/base.pt` | Most recent training checkpoint. Gitignored. |
| `checkpoints/base_best.pt` | Lowest-validation-loss checkpoint. Gitignored. Stage 3 loads this. |

The split between `model.py` (architecture) and `pretrain_utils.py` (training-specific) means Stages 3 and 4 can reuse the model code without inheriting the pretraining loop's complexity. `data_utils.py` houses the prose encoding because Stage 3 will need it for SFT prep.

---

## Cache, Targets, and Note on Token Count

The design assumes ~40MB of prose and 10-15M tokens. Our actual corpus is 25MB (corrected during Stage 1) which encodes to roughly 6M tokens. With `max_steps=50000 × batch_size=32 × context_length=256 × grad_accum=4 = 1.6B tokens-seen`, the model will see each token of training data ~267 times.

That's heavy overtraining vs. Chinchilla's 20×-model-size guidance. The design author noted this is acceptable for narrow data; the implementer running Task 18 can lower `max_steps` (e.g., to 20000) if validation loss starts climbing. Trust the design's defaults until live data shows otherwise.

---

## Task 1: Project Setup

**Files:**
- Modify: `requirements.txt`
- Modify: `.gitignore`

- [ ] **Step 1: Add the dependency**

Update `requirements.txt`:

```
anthropic>=0.40.0
numpy>=1.26.0
pytest>=8.0.0
pytest-asyncio>=0.23.0
tokenizers>=0.21.0
torch>=2.4.0
```

`torch>=2.4.0` because `nn.RMSNorm` was added in 2.4 (we don't use it directly but it indicates the version is recent enough for everything else we need, including stable MPS). `bfloat16` and `torch.compile` are NOT used (per design — both flaky on MPS).

- [ ] **Step 2: Add data tensor cache files to `.gitignore`**

Add the line `data/*.pt` to `.gitignore` after the existing `data/*.jsonl`. The encoded token tensors are huge regenerable artifacts.

After the change, `.gitignore` should contain (among existing lines):

```
data/*.jsonl
data/*.pt
checkpoints/*.pt
```

- [ ] **Step 3: Install and verify torch detects MPS / falls back cleanly**

Run:

```bash
source .venv/bin/activate && pip install -r requirements.txt && python -c "
import torch
print('torch:', torch.__version__)
print('mps available:', torch.backends.mps.is_available())
print('cuda available:', torch.cuda.is_available())
"
```

Expected: torch version 2.4+ printed, `mps available: True` on M-series Mac (or False on Linux/CI), no errors.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt .gitignore
git commit -m "Stage 2: add torch dependency and gitignore data tensor cache"
```

---

## Task 2: PretrainConfig Dataclass

**Files:**
- Create: `pretrain_config.py`
- Test: `tests/test_pretrain_config.py`

The hyperparameters live in a single dataclass per README convention. Putting it in its own module (`pretrain_config.py`) lets every other module import it without circular dependencies.

- [ ] **Step 1: Write the failing test**

`tests/test_pretrain_config.py`:

```python
from pretrain_config import PretrainConfig


def test_pretrain_config_defaults_match_design():
    cfg = PretrainConfig()
    # Model dimensions (from README)
    assert cfg.vocab_size == 8192
    assert cfg.context_length == 256
    assert cfg.embed_dim == 256
    assert cfg.n_layers == 8
    assert cfg.n_heads == 8
    assert cfg.ffn_dim == 1024
    assert cfg.dropout == 0.1

    # Training
    assert cfg.batch_size == 32
    assert cfg.grad_accum_steps == 4
    assert cfg.max_steps == 50000
    assert cfg.learning_rate == 3e-4
    assert cfg.min_learning_rate == 3e-5
    assert cfg.warmup_steps == 1000
    assert cfg.weight_decay == 0.1
    assert cfg.grad_clip == 1.0
    assert cfg.beta1 == 0.9
    assert cfg.beta2 == 0.95

    # Logging / checkpointing
    assert cfg.eval_interval == 500
    assert cfg.eval_iters == 50
    assert cfg.log_interval == 10
    assert cfg.save_interval == 2000


def test_head_dim_divides_embed_dim():
    cfg = PretrainConfig()
    assert cfg.embed_dim % cfg.n_heads == 0, "n_heads must divide embed_dim"


def test_effective_batch_size_is_128():
    cfg = PretrainConfig()
    assert cfg.batch_size * cfg.grad_accum_steps == 128
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pretrain_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'pretrain_config'`.

- [ ] **Step 3: Implement `pretrain_config.py`**

```python
"""Hyperparameters for Stage 2 pretraining.

Defaults locked per DESIGN_2. The 10M-parameter model dimensions come from
the README's shared model conventions; the optimization defaults follow
the GPT/Llama small-model standard (LR 3e-4, beta2 0.95, weight decay 0.1,
grad clip 1.0, cosine schedule with 1000-step warmup).
"""
from dataclasses import dataclass


@dataclass
class PretrainConfig:
    # Model dimensions (locked across every training stage; from README)
    vocab_size: int = 8192
    context_length: int = 256
    embed_dim: int = 256
    n_layers: int = 8
    n_heads: int = 8        # per-head dim = embed_dim / n_heads = 32
    ffn_dim: int = 1024     # 4x embed_dim, standard transformer ratio
    dropout: float = 0.1    # residual dropout; pretraining only

    # Training
    batch_size: int = 32
    grad_accum_steps: int = 4    # Effective batch = 128
    max_steps: int = 50000
    learning_rate: float = 3e-4   # Karpathy constant
    min_learning_rate: float = 3e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95           # LLM standard; lower than Adam's 0.999

    # Logging / checkpointing
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 10
    save_interval: int = 2000

    # I/O paths
    prose_path: str = "data/prose.jsonl"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    train_tokens_path: str = "data/prose_tokens.pt"
    val_tokens_path: str = "data/val_tokens.pt"
    checkpoint_path: str = "checkpoints/base.pt"
    best_checkpoint_path: str = "checkpoints/base_best.pt"

    # Reproducibility
    seed: int = 42
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pretrain_config.py -v`
Expected: 3 PASSED.

- [ ] **Step 5: Commit**

```bash
git add pretrain_config.py tests/test_pretrain_config.py
git commit -m "Stage 2: PretrainConfig dataclass with all hyperparameters"
```

---

## Task 3: RMSNorm Layer

**Files:**
- Create: `model.py`
- Test: `tests/test_model.py`

RMSNorm normalizes a vector by its RMS (root mean square) and scales by a learned per-feature parameter. Same role as LayerNorm but without the per-feature mean subtraction. The mean centering of LayerNorm doesn't help LLM stability and skipping it saves a tiny bit of compute.

- [ ] **Step 1: Write the failing test**

`tests/test_model.py`:

```python
import torch

from model import RMSNorm


def test_rmsnorm_preserves_shape():
    norm = RMSNorm(dim=64)
    x = torch.randn(2, 10, 64)
    y = norm(x)
    assert y.shape == x.shape


def test_rmsnorm_normalizes_to_unit_rms():
    norm = RMSNorm(dim=64)
    x = torch.randn(4, 64) * 100  # arbitrarily-scaled input
    y = norm(x)
    # After normalization (and with weight=1), each row should have RMS ~= 1
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)


def test_rmsnorm_scale_is_applied():
    """If we set the scale weight to 2.0, output should have RMS ~= 2.0."""
    norm = RMSNorm(dim=64)
    with torch.no_grad():
        norm.weight.fill_(2.0)
    x = torch.randn(4, 64)
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.full_like(rms, 2.0), atol=1e-5)


def test_rmsnorm_weight_initialized_to_ones():
    norm = RMSNorm(dim=64)
    assert torch.all(norm.weight == 1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'model'`.

- [ ] **Step 3: Implement RMSNorm in `model.py`**

```python
"""Transformer architecture for Stage 2 pretraining.

Pre-norm decoder-only transformer with RMSNorm, RoPE, SwiGLU FFN, and
tied input/output embeddings. Matches the modern small-LLM stack
(Llama 3, Mistral, Qwen). All choices documented in DESIGN_2.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square layer normalization.

    Like LayerNorm but without the per-feature mean subtraction. Each
    feature is divided by the RMS of the input vector, then multiplied by
    a learned per-feature scale. No bias.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMS computed over the last dim
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
git add model.py tests/test_model.py
git commit -m "Stage 2: RMSNorm layer"
```

---

## Task 4: RoPE (Rotary Position Embeddings)

**Files:**
- Modify: `model.py`
- Modify: `tests/test_model.py`

RoPE encodes position information by rotating pairs of dimensions in Q and K vectors before the attention dot product. The rotation angle depends on (position, dimension index, base frequency). The result: the attention score between positions i and j depends on (i - j) — relative position, not absolute.

The implementation has two parts: (1) precompute cos/sin tables for all positions and dimension pairs, (2) apply the rotation to a Q or K tensor.

- [ ] **Step 1: Add tests**

Append to `tests/test_model.py`:

```python
from model import precompute_rope_cache, apply_rope


def test_precompute_rope_cache_shape():
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=256, base=10000.0)
    # head_dim/2 because each pair of dims shares one rotation angle
    assert cos.shape == (256, 16)
    assert sin.shape == (256, 16)


def test_apply_rope_preserves_shape():
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=128, base=10000.0)
    # x: (batch, n_heads, seq_len, head_dim)
    x = torch.randn(2, 4, 64, 32)
    rotated = apply_rope(x, cos[:64], sin[:64])
    assert rotated.shape == x.shape


def test_apply_rope_position_zero_is_identity():
    """RoPE at position 0 means rotation by 0 radians — no change."""
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=128, base=10000.0)
    x = torch.randn(2, 4, 1, 32)  # only position 0
    rotated = apply_rope(x, cos[:1], sin[:1])
    assert torch.allclose(rotated, x, atol=1e-6)


def test_apply_rope_preserves_norm():
    """Rotation preserves vector length. Norm before == norm after."""
    cos, sin = precompute_rope_cache(head_dim=32, max_seq_len=128, base=10000.0)
    x = torch.randn(2, 4, 64, 32)
    rotated = apply_rope(x, cos[:64], sin[:64])
    norm_before = x.pow(2).sum(dim=-1)
    norm_after = rotated.pow(2).sum(dim=-1)
    assert torch.allclose(norm_before, norm_after, atol=1e-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: 4 new tests FAIL with `ImportError: cannot import name 'precompute_rope_cache'`.

- [ ] **Step 3: Implement RoPE in `model.py`**

Append to `model.py`:

```python
def precompute_rope_cache(
    head_dim: int, max_seq_len: int, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos and sin tables for RoPE.

    Returns (cos, sin) each of shape (max_seq_len, head_dim/2).

    Each pair of dimensions (2k, 2k+1) shares an inverse-frequency
    `1 / base^(2k/head_dim)`. The angle for position p, pair k is
    p * inv_freq[k]. We precompute cos and sin of these angles once
    and reuse them across the whole training run.
    """
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half).float() / half))
    positions = torch.arange(max_seq_len).float()
    angles = positions[:, None] * inv_freq[None, :]  # (max_seq_len, half)
    return angles.cos(), angles.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE rotation to a Q or K tensor.

    x:   (batch, n_heads, seq_len, head_dim)
    cos: (seq_len, head_dim/2) — sliced from the precomputed cache
    sin: (seq_len, head_dim/2)

    Splits the last dim into pairs (x_even, x_odd), rotates each pair by
    the per-position angle, then re-interleaves.
    """
    # Split into even and odd halves of the head_dim
    x_even = x[..., 0::2]   # (B, H, T, head_dim/2)
    x_odd = x[..., 1::2]    # (B, H, T, head_dim/2)

    # Broadcast cos/sin to match x's batch and head dims
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    # Rotation: [x_even, x_odd] -> [x_even * cos - x_odd * sin, x_even * sin + x_odd * cos]
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos

    # Re-interleave
    rotated = torch.stack([rotated_even, rotated_odd], dim=-1)
    return rotated.flatten(-2)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: all 8 tests PASS (4 RMSNorm + 4 RoPE).

- [ ] **Step 5: Commit**

```bash
git add model.py tests/test_model.py
git commit -m "Stage 2: RoPE precompute and apply"
```

---

## Task 5: Self-Attention Block

**Files:**
- Modify: `model.py`
- Modify: `tests/test_model.py`

Multi-head causal self-attention with RoPE applied to Q and K. Uses `F.scaled_dot_product_attention` (the optimized PyTorch kernel) for the actual softmax/dot-product/mask. We just need to project to Q/K/V, apply RoPE, reshape for heads, call SDPA, reshape back, project out.

- [ ] **Step 1: Add tests**

Append to `tests/test_model.py`:

```python
from model import Attention


def test_attention_preserves_shape():
    attn = Attention(embed_dim=64, n_heads=4, max_seq_len=128, dropout=0.0)
    x = torch.randn(2, 32, 64)
    y = attn(x)
    assert y.shape == x.shape


def test_attention_is_causal():
    """Token at position t must not depend on positions > t.

    Test by changing token at position T-1 and checking that outputs at
    positions < T-1 are unchanged.
    """
    torch.manual_seed(0)
    attn = Attention(embed_dim=64, n_heads=4, max_seq_len=128, dropout=0.0)
    attn.eval()

    x1 = torch.randn(1, 32, 64)
    x2 = x1.clone()
    x2[0, 31, :] = torch.randn(64)  # change only the last token

    with torch.no_grad():
        y1 = attn(x1)
        y2 = attn(x2)

    # Positions 0..30 should be identical between y1 and y2
    assert torch.allclose(y1[:, :31, :], y2[:, :31, :], atol=1e-5)
    # Position 31 should differ
    assert not torch.allclose(y1[:, 31, :], y2[:, 31, :], atol=1e-5)


def test_attention_rejects_seq_longer_than_max():
    """RoPE cache is precomputed for max_seq_len; longer inputs would
    index past the cache."""
    attn = Attention(embed_dim=64, n_heads=4, max_seq_len=64, dropout=0.0)
    x = torch.randn(1, 65, 64)
    import pytest as _pytest
    with _pytest.raises((IndexError, RuntimeError, AssertionError)):
        attn(x)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: 3 new tests FAIL with `ImportError: cannot import name 'Attention'`.

- [ ] **Step 3: Implement Attention**

Append to `model.py`:

```python
class Attention(nn.Module):
    """Multi-head causal self-attention with RoPE on Q and K.

    Uses F.scaled_dot_product_attention for the dot-product / softmax /
    causal-mask kernel — the optimized PyTorch path. We apply RoPE to Q
    and K before calling SDPA so position info enters the attention score.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        max_seq_len: int,
        dropout: float,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self.dropout = dropout

        # Q, K, V projections — no biases (Llama convention)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Precompute RoPE cache; register as buffer so it moves with .to(device)
        cos, sin = precompute_rope_cache(self.head_dim, max_seq_len, rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        assert T <= self.max_seq_len, f"seq_len {T} exceeds max {self.max_seq_len}"

        # Project to Q, K, V and reshape to (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K (not V)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # SDPA with causal mask. Dropout only used during training inside SDPA.
        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )

        # Merge heads back: (B, n_heads, T, head_dim) -> (B, T, embed_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: all 11 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add model.py tests/test_model.py
git commit -m "Stage 2: Attention block (multi-head + RoPE + causal SDPA)"
```

---

## Task 6: SwiGLU FFN

**Files:**
- Modify: `model.py`
- Modify: `tests/test_model.py`

SwiGLU is a gated FFN: `down_proj(silu(gate_proj(x)) * up_proj(x))`. Three linear layers, no biases. Gate and up are computed in parallel; their element-wise product is the gated representation; down projects back to embed_dim.

- [ ] **Step 1: Add tests**

Append to `tests/test_model.py`:

```python
from model import SwiGLU


def test_swiglu_preserves_shape():
    ffn = SwiGLU(embed_dim=64, ffn_dim=256)
    x = torch.randn(2, 32, 64)
    y = ffn(x)
    assert y.shape == x.shape


def test_swiglu_has_no_biases():
    ffn = SwiGLU(embed_dim=64, ffn_dim=256)
    for name, module in ffn.named_modules():
        if isinstance(module, nn.Linear):
            assert module.bias is None, f"{name} has a bias; design says no biases"


def test_swiglu_gate_zero_produces_zero():
    """If gate_proj(x) is 0, silu(0) = 0, so silu(gate)*up = 0, so output = 0."""
    ffn = SwiGLU(embed_dim=64, ffn_dim=256)
    with torch.no_grad():
        ffn.gate_proj.weight.zero_()
    x = torch.randn(2, 32, 64)
    y = ffn(x)
    assert torch.allclose(y, torch.zeros_like(y), atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: 3 new tests FAIL with `ImportError: cannot import name 'SwiGLU'`.

- [ ] **Step 3: Implement SwiGLU**

Append to `model.py`:

```python
class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (gated).

    Output: down_proj(silu(gate_proj(x)) * up_proj(x))

    Three linear layers, no biases. Outperforms ReLU and GELU at small
    scale; standard since Llama 1.
    """

    def __init__(self, embed_dim: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: all 14 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add model.py tests/test_model.py
git commit -m "Stage 2: SwiGLU FFN"
```

---

## Task 7: Transformer Block

**Files:**
- Modify: `model.py`
- Modify: `tests/test_model.py`

Pre-norm transformer block: input → RMSNorm → Attention → residual add → RMSNorm → SwiGLU → residual add. Residual dropout applied to the attention output and FFN output before the residual add.

- [ ] **Step 1: Add tests**

Append to `tests/test_model.py`:

```python
from model import TransformerBlock


def test_transformer_block_preserves_shape():
    block = TransformerBlock(
        embed_dim=64, n_heads=4, ffn_dim=256, max_seq_len=128, dropout=0.0
    )
    x = torch.randn(2, 32, 64)
    y = block(x)
    assert y.shape == x.shape


def test_transformer_block_residual():
    """With all sub-layer outputs zeroed, output should equal input
    (residual passes through)."""
    torch.manual_seed(0)
    block = TransformerBlock(
        embed_dim=64, n_heads=4, ffn_dim=256, max_seq_len=128, dropout=0.0
    )
    # Zero out the output projections of attention and FFN so they
    # produce zero — residuals should make output == input.
    with torch.no_grad():
        block.attn.o_proj.weight.zero_()
        block.ffn.down_proj.weight.zero_()
    x = torch.randn(2, 32, 64)
    block.eval()
    with torch.no_grad():
        y = block(x)
    assert torch.allclose(y, x, atol=1e-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: 2 new tests FAIL with `ImportError: cannot import name 'TransformerBlock'`.

- [ ] **Step 3: Implement TransformerBlock**

Append to `model.py`:

```python
class TransformerBlock(nn.Module):
    """Pre-norm transformer block: RMSNorm -> Attention -> residual ->
    RMSNorm -> SwiGLU -> residual.

    Residual dropout (after attention output, before residual add) is
    applied during training only.
    """

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        ffn_dim: int,
        max_seq_len: int,
        dropout: float,
    ):
        super().__init__()
        self.norm1 = RMSNorm(embed_dim)
        self.attn = Attention(embed_dim, n_heads, max_seq_len, dropout)
        self.norm2 = RMSNorm(embed_dim)
        self.ffn = SwiGLU(embed_dim, ffn_dim)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.resid_dropout(self.attn(self.norm1(x)))
        x = x + self.resid_dropout(self.ffn(self.norm2(x)))
        return x
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: all 16 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add model.py tests/test_model.py
git commit -m "Stage 2: TransformerBlock (pre-norm + residual + dropout)"
```

---

## Task 8: Full Transformer Model

**Files:**
- Modify: `model.py`
- Modify: `tests/test_model.py`

The full model: token embedding → N transformer blocks → final RMSNorm → tied output head. The output head shares weights with the input embedding (saves ~2M params, standard).

- [ ] **Step 1: Add tests**

Append to `tests/test_model.py`:

```python
from model import Transformer

from pretrain_config import PretrainConfig


def test_transformer_output_shape_is_logits():
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    x = torch.randint(0, 64, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 64)


def test_transformer_tied_embeddings():
    """Input embedding and output head share the same parameter."""
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    # The lm_head.weight is the same Tensor object as embed.weight
    assert model.lm_head.weight is model.embed.weight


def test_transformer_param_count_is_about_10m_with_default_config():
    """Sanity: full-config model is roughly 10M params per the README."""
    cfg = PretrainConfig()
    model = Transformer(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    # Tied embeddings means the embedding+head shows up once, not twice.
    # ~10M target with some headroom each side.
    assert 8_000_000 < n_params < 14_000_000, f"got {n_params}"


def test_transformer_no_biases():
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            assert m.bias is None, f"{name} has a bias"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: 4 new tests FAIL with `ImportError: cannot import name 'Transformer'`.

- [ ] **Step 3: Implement Transformer**

Append to `model.py`:

```python
class Transformer(nn.Module):
    """Decoder-only transformer with tied input/output embeddings.

    Input: (batch, seq_len) integer token IDs.
    Output: (batch, seq_len, vocab_size) logits over the vocabulary.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=cfg.embed_dim,
                n_heads=cfg.n_heads,
                ffn_dim=cfg.ffn_dim,
                max_seq_len=cfg.context_length,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.n_layers)
        ])
        self.final_norm = RMSNorm(cfg.embed_dim)
        # Tied output head: the same parameter as the input embedding.
        self.lm_head = nn.Linear(cfg.embed_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return self.lm_head(x)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: all 20 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add model.py tests/test_model.py
git commit -m "Stage 2: full Transformer with tied embeddings"
```

---

## Task 9: GPT-2-Style Initialization

**Files:**
- Modify: `model.py`
- Modify: `tests/test_model.py`

PyTorch's default Linear init is Kaiming uniform, which doesn't work well for transformers at depth. Standard practice is `normal(0, 0.02)` for linear and embedding weights.

- [ ] **Step 1: Add tests**

Append to `tests/test_model.py`:

```python
def test_initialized_weight_std_is_about_002():
    """After init_weights, linear and embedding weights have std ~0.02."""
    cfg = PretrainConfig(
        vocab_size=512, context_length=64, embed_dim=128, n_layers=4,
        n_heads=4, ffn_dim=256, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)

    # Check a couple of layers
    embed_std = model.embed.weight.std().item()
    assert 0.015 < embed_std < 0.025

    first_q = model.blocks[0].attn.q_proj.weight.std().item()
    assert 0.015 < first_q < 0.025


def test_initialized_rmsnorm_weights_are_ones():
    cfg = PretrainConfig(
        vocab_size=512, context_length=64, embed_dim=128, n_layers=4,
        n_heads=4, ffn_dim=256, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)

    assert torch.all(model.final_norm.weight == 1.0)
    for block in model.blocks:
        assert torch.all(block.norm1.weight == 1.0)
        assert torch.all(block.norm2.weight == 1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model.py -v`
Expected: 2 new tests FAIL with `AttributeError: 'Transformer' object has no attribute '_init_weights'`.

- [ ] **Step 3: Add `_init_weights` method to Transformer**

In `model.py`, add the following method to the `Transformer` class:

```python
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """GPT-2 style init: linear and embedding weights ~ N(0, 0.02),
        RMSNorm scale = 1.0, no biases (verified separately)."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_model.py -v`
Expected: all 22 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add model.py tests/test_model.py
git commit -m "Stage 2: GPT-2 style weight initialization"
```

---

## Task 10: Encode Prose to Token Tensor

**Files:**
- Create: `data_utils.py`
- Test: `tests/test_data_utils.py`

Read `prose.jsonl`, tokenize each `text` field, prepend `<bos>` and append `<eos>`, concatenate to one 1D tensor, save to disk. Skipped on re-runs if the cached tensor exists. The function returns the tensor either way.

- [ ] **Step 1: Write failing tests**

`tests/test_data_utils.py`:

```python
import json
import torch

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

from data_utils import encode_prose_to_tokens


def _tiny_tokenizer(tmp_path):
    """Build a tiny tokenizer for tests with the same special-token layout."""
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=400,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(["hello world", "useState rocks"], trainer=trainer)
    p = tmp_path / "tok.json"
    tok.save(str(p))
    return str(p)


def test_encode_prose_to_tokens_concatenates_with_bos_eos(tmp_path):
    tok_path = _tiny_tokenizer(tmp_path)
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        f.write(json.dumps({"text": "hello"}) + "\n")
        f.write(json.dumps({"text": "world"}) + "\n")

    out_path = tmp_path / "tokens.pt"
    tokens = encode_prose_to_tokens(
        prose_path=str(prose_path),
        tokenizer_path=tok_path,
        output_path=str(out_path),
    )

    assert isinstance(tokens, torch.Tensor)
    assert tokens.dim() == 1
    assert tokens.dtype == torch.int64

    # Each line gets <bos>(1) ... <eos>(2) wrapped around it
    assert tokens[0].item() == 1   # <bos>
    assert (tokens == 2).sum().item() == 2  # one <eos> per line
    assert (tokens == 1).sum().item() == 2  # one <bos> per line


def test_encode_prose_to_tokens_caches_to_disk(tmp_path):
    tok_path = _tiny_tokenizer(tmp_path)
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        f.write(json.dumps({"text": "hello"}) + "\n")

    out_path = tmp_path / "tokens.pt"
    encode_prose_to_tokens(
        prose_path=str(prose_path),
        tokenizer_path=tok_path,
        output_path=str(out_path),
    )
    assert out_path.exists()


def test_encode_prose_to_tokens_uses_cache(tmp_path):
    """If the output file exists, the function loads it instead of re-encoding."""
    tok_path = _tiny_tokenizer(tmp_path)
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        f.write(json.dumps({"text": "hello"}) + "\n")

    out_path = tmp_path / "tokens.pt"
    # Pre-create a fake cache with known content
    fake = torch.tensor([99, 98, 97], dtype=torch.int64)
    torch.save(fake, str(out_path))

    tokens = encode_prose_to_tokens(
        prose_path=str(prose_path),
        tokenizer_path=tok_path,
        output_path=str(out_path),
    )
    assert torch.equal(tokens, fake)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_utils.py -v`
Expected: 3 tests FAIL with `ModuleNotFoundError: No module named 'data_utils'`.

- [ ] **Step 3: Implement `data_utils.py`**

```python
"""Data pipeline shared between Stage 2 (pretraining) and Stage 3 (SFT).

Two responsibilities for now:
1. Encode the prose corpus to a 1D token tensor and cache it to disk.
2. Sample random fixed-length windows from that tensor (the get_batch
   function below).
"""
import json
import os
from pathlib import Path

import torch
from tokenizers import Tokenizer


def encode_prose_to_tokens(
    prose_path: str,
    tokenizer_path: str,
    output_path: str,
) -> torch.Tensor:
    """Encode every paragraph in prose.jsonl to a 1D int64 tensor.

    Each paragraph is wrapped with <bos> at the start and <eos> at the end
    (so the model learns sequence boundaries), then all sequences are
    concatenated into one long tensor.

    The tensor is saved to output_path. On subsequent calls, if
    output_path exists, it is loaded directly and returned without
    re-encoding.
    """
    if os.path.exists(output_path):
        return torch.load(output_path, map_location="cpu", weights_only=False)

    tokenizer = Tokenizer.from_file(tokenizer_path)
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    assert bos_id is not None and eos_id is not None, "tokenizer missing <bos>/<eos>"

    all_ids: list[int] = []
    with open(prose_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line)["text"]
            ids = tokenizer.encode(text).ids
            all_ids.append(bos_id)
            all_ids.extend(ids)
            all_ids.append(eos_id)

    tokens = torch.tensor(all_ids, dtype=torch.int64)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(tokens, output_path)
    return tokens
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_data_utils.py -v`
Expected: 3 PASSED.

- [ ] **Step 5: Commit**

```bash
git add data_utils.py tests/test_data_utils.py
git commit -m "Stage 2: encode_prose_to_tokens with disk cache"
```

---

## Task 11: Train/Val Split + Batch Sampler

**Files:**
- Modify: `data_utils.py`
- Modify: `tests/test_data_utils.py`

Two helpers: `split_train_val(prose_path, ...)` writes both `prose_tokens.pt` (first 95% of paragraphs) and `val_tokens.pt` (last 5%); `get_batch(tokens, batch_size, context_length, device)` samples a (B, T) input/target pair from a token tensor.

- [ ] **Step 1: Add tests**

Append to `tests/test_data_utils.py`:

```python
from data_utils import split_train_val, get_batch


def test_split_train_val_writes_both_files(tmp_path):
    tok_path = _tiny_tokenizer(tmp_path)
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        for i in range(100):
            f.write(json.dumps({"text": f"line {i}"}) + "\n")

    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"
    train_tokens, val_tokens = split_train_val(
        prose_path=str(prose_path),
        tokenizer_path=tok_path,
        train_path=str(train_path),
        val_path=str(val_path),
        val_fraction=0.05,
    )

    assert train_path.exists()
    assert val_path.exists()
    # 100 lines × 5% = last 5 lines as val
    # Both should be non-empty 1D int64 tensors
    assert train_tokens.dim() == 1 and train_tokens.dtype == torch.int64
    assert val_tokens.dim() == 1 and val_tokens.dtype == torch.int64
    # Train should be ~19x the size of val
    assert len(train_tokens) > 10 * len(val_tokens)


def test_get_batch_shapes():
    tokens = torch.arange(10000, dtype=torch.int64)
    x, y = get_batch(tokens, batch_size=4, context_length=64, device="cpu")
    assert x.shape == (4, 64)
    assert y.shape == (4, 64)


def test_get_batch_y_is_x_shifted_by_one():
    tokens = torch.arange(10000, dtype=torch.int64)
    torch.manual_seed(0)
    x, y = get_batch(tokens, batch_size=2, context_length=8, device="cpu")
    # y[i, t] should equal x[i, t] + 1 (since tokens is 0,1,2,...)
    assert torch.equal(y, x + 1)


def test_get_batch_indices_in_bounds():
    tokens = torch.arange(100, dtype=torch.int64)
    # 50 trials with various sizes, ensure no out-of-range read
    for _ in range(50):
        x, y = get_batch(tokens, batch_size=4, context_length=8, device="cpu")
        assert x.max().item() < 100 and y.max().item() < 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data_utils.py -v`
Expected: 4 new tests FAIL with `ImportError: cannot import name 'split_train_val'`.

- [ ] **Step 3: Implement the helpers**

Append to `data_utils.py`:

```python
def split_train_val(
    prose_path: str,
    tokenizer_path: str,
    train_path: str,
    val_path: str,
    val_fraction: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split prose.jsonl into train (first 1-val_fraction) and val
    (last val_fraction) by line index, encode each half independently,
    save both to disk.

    Returns (train_tokens, val_tokens). On re-runs, if both cache files
    exist, they're loaded from disk without re-encoding.
    """
    if os.path.exists(train_path) and os.path.exists(val_path):
        return (
            torch.load(train_path, map_location="cpu", weights_only=False),
            torch.load(val_path, map_location="cpu", weights_only=False),
        )

    tokenizer = Tokenizer.from_file(tokenizer_path)
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")

    with open(prose_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    n_val = max(1, int(len(lines) * val_fraction))
    train_lines = lines[:-n_val]
    val_lines = lines[-n_val:]

    def _encode(lines: list[str]) -> torch.Tensor:
        ids: list[int] = []
        for line in lines:
            text = json.loads(line)["text"]
            ids.append(bos_id)
            ids.extend(tokenizer.encode(text).ids)
            ids.append(eos_id)
        return torch.tensor(ids, dtype=torch.int64)

    train_tokens = _encode(train_lines)
    val_tokens = _encode(val_lines)

    Path(train_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(train_tokens, train_path)
    torch.save(val_tokens, val_path)
    return train_tokens, val_tokens


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a (batch_size, context_length) input/target pair.

    Each row is a window into the flat token tensor. The target is the
    input shifted by one — the model predicts each next token.
    """
    n = len(tokens)
    starts = torch.randint(0, n - context_length - 1, (batch_size,))
    x = torch.stack([tokens[s : s + context_length] for s in starts])
    y = torch.stack([tokens[s + 1 : s + context_length + 1] for s in starts])
    return x.to(device), y.to(device)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_data_utils.py -v`
Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add data_utils.py tests/test_data_utils.py
git commit -m "Stage 2: train/val split + get_batch sampler"
```

---

## Task 12: Optimizer Setup (AdamW with parameter groups)

**Files:**
- Create: `pretrain_utils.py`
- Test: `tests/test_pretrain_utils.py`

Weight decay applies to weight matrices but NOT to biases or RMSNorm scales. Standard practice. The function builds two parameter groups (decayed and not) and returns an AdamW optimizer.

- [ ] **Step 1: Write failing tests**

`tests/test_pretrain_utils.py`:

```python
import torch
import torch.nn as nn

from model import RMSNorm
from pretrain_utils import build_optimizer


def test_build_optimizer_separates_decay_and_no_decay():
    # A model with one Linear (should decay) and one RMSNorm (should not)
    model = nn.Sequential(
        nn.Linear(8, 8, bias=False),
        RMSNorm(8),
        nn.Linear(8, 4, bias=False),
    )
    opt = build_optimizer(
        model, learning_rate=1e-3, weight_decay=0.1, betas=(0.9, 0.95),
    )
    assert isinstance(opt, torch.optim.AdamW)
    # Two param groups: one with weight_decay > 0, one with weight_decay 0
    decays = [g["weight_decay"] for g in opt.param_groups]
    assert 0.1 in decays
    assert 0.0 in decays


def test_build_optimizer_rmsnorm_in_no_decay_group():
    model = nn.Sequential(
        nn.Linear(8, 8, bias=False),
        RMSNorm(8),
    )
    opt = build_optimizer(
        model, learning_rate=1e-3, weight_decay=0.1, betas=(0.9, 0.95),
    )
    no_decay_group = next(g for g in opt.param_groups if g["weight_decay"] == 0.0)
    # The RMSNorm weight should be in the no-decay group
    rmsnorm_param = model[1].weight
    assert any(p is rmsnorm_param for p in no_decay_group["params"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: 2 FAIL with `ModuleNotFoundError: No module named 'pretrain_utils'`.

- [ ] **Step 3: Implement `pretrain_utils.py`**

```python
"""Pretrain-specific helpers: optimizer setup, LR schedule, sampling,
NaN watchdog, checkpoint I/O.

Separated from model.py because Stages 3, 4, 5 reuse the architecture
but not the pretraining loop.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model import RMSNorm


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
) -> torch.optim.AdamW:
    """Two parameter groups: weight matrices get weight decay; RMSNorm
    scales and any biases do not. Standard for LLM training.
    """
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for module in model.modules():
        if isinstance(module, RMSNorm):
            no_decay_params.append(module.weight)
        elif isinstance(module, (nn.Linear, nn.Embedding)):
            decay_params.append(module.weight)
            if isinstance(module, nn.Linear) and module.bias is not None:
                no_decay_params.append(module.bias)

    # Deduplicate while preserving order — tied embeddings appear twice.
    seen = set()
    decay_params = [p for p in decay_params if not (id(p) in seen or seen.add(id(p)))]
    seen = set()
    no_decay_params = [p for p in no_decay_params if not (id(p) in seen or seen.add(id(p)))]

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=betas,
    )
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: 2 PASSED.

- [ ] **Step 5: Commit**

```bash
git add pretrain_utils.py tests/test_pretrain_utils.py
git commit -m "Stage 2: optimizer setup with weight decay parameter groups"
```

---

## Task 13: Cosine Learning-Rate Schedule

**Files:**
- Modify: `pretrain_utils.py`
- Modify: `tests/test_pretrain_utils.py`

Linear warmup from 0 to `learning_rate` over `warmup_steps`, then cosine decay from `learning_rate` to `min_learning_rate` over the remaining steps.

- [ ] **Step 1: Add tests**

Append to `tests/test_pretrain_utils.py`:

```python
import math

from pretrain_utils import cosine_lr_with_warmup


def test_lr_at_step_zero_is_zero():
    lr = cosine_lr_with_warmup(
        step=0, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert lr == 0.0


def test_lr_at_warmup_end_is_max_lr():
    lr = cosine_lr_with_warmup(
        step=1000, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert math.isclose(lr, 3e-4, rel_tol=1e-6)


def test_lr_at_max_steps_is_min_lr():
    lr = cosine_lr_with_warmup(
        step=50000, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert math.isclose(lr, 3e-5, rel_tol=1e-6)


def test_lr_after_max_steps_clamps_to_min():
    lr = cosine_lr_with_warmup(
        step=99999, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert lr == 3e-5


def test_lr_in_warmup_is_linear():
    """At halfway through warmup, lr should be max_lr/2."""
    lr = cosine_lr_with_warmup(
        step=500, max_lr=3e-4, min_lr=3e-5, warmup_steps=1000, max_steps=50000,
    )
    assert math.isclose(lr, 1.5e-4, rel_tol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: 5 new tests FAIL.

- [ ] **Step 3: Implement the schedule**

Append to `pretrain_utils.py`:

```python
import math


def cosine_lr_with_warmup(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Linear warmup then cosine decay.

    - step in [0, warmup_steps]: lr = max_lr * step / warmup_steps
    - step in (warmup_steps, max_steps]: cosine from max_lr down to min_lr
    - step > max_steps: clamped to min_lr
    """
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cos_factor
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add pretrain_utils.py tests/test_pretrain_utils.py
git commit -m "Stage 2: cosine LR schedule with linear warmup"
```

---

## Task 14: Sampling for In-Training Generation

**Files:**
- Modify: `pretrain_utils.py`
- Modify: `tests/test_pretrain_utils.py`

Generate `max_new_tokens` from a starting prompt. Uses temperature + top-k sampling. Called every `eval_interval` so we can read what the model is producing.

- [ ] **Step 1: Add tests**

Append to `tests/test_pretrain_utils.py`:

```python
from pretrain_config import PretrainConfig
from model import Transformer
from pretrain_utils import generate


def test_generate_returns_correct_token_count():
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.eval()
    prompt = torch.tensor([[1, 5, 7]], dtype=torch.int64)  # (1, 3)
    out = generate(model, prompt, max_new_tokens=10, temperature=1.0, top_k=5)
    # Output is the prompt + 10 new tokens
    assert out.shape == (1, 13)
    # First 3 tokens unchanged
    assert torch.equal(out[0, :3], prompt[0])


def test_generate_respects_top_k():
    """With top_k=1 and temperature=1, output is deterministic given seed."""
    cfg = PretrainConfig(
        vocab_size=64, context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    model.eval()
    prompt = torch.tensor([[1, 5, 7]], dtype=torch.int64)

    torch.manual_seed(0)
    out_a = generate(model, prompt, max_new_tokens=10, temperature=1.0, top_k=1)
    torch.manual_seed(0)
    out_b = generate(model, prompt, max_new_tokens=10, temperature=1.0, top_k=1)
    assert torch.equal(out_a, out_b)


def test_generate_truncates_prompt_to_context_length():
    """If prompt is longer than context_length, only the last context_length
    tokens are used (the model can't see further back)."""
    cfg = PretrainConfig(
        vocab_size=64, context_length=8, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.eval()
    long_prompt = torch.tensor([[i for i in range(20)]], dtype=torch.int64)
    out = generate(model, long_prompt, max_new_tokens=3, temperature=1.0, top_k=5)
    # Output is 23 tokens (20 prompt + 3 new). Generation works without
    # crashing despite prompt > context_length.
    assert out.shape == (1, 23)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: 3 new tests FAIL with `ImportError: cannot import name 'generate'`.

- [ ] **Step 3: Implement generate**

Append to `pretrain_utils.py`:

```python
@torch.no_grad()
def generate(
    model,
    prompt: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.8,
    top_k: int = 40,
) -> torch.Tensor:
    """Autoregressive generation with temperature + top-k sampling.

    prompt: (batch, prompt_len) int64
    Returns: (batch, prompt_len + max_new_tokens) int64

    If the running sequence exceeds context_length, only the last
    context_length tokens are fed to the model on each step.
    """
    model.eval()
    out = prompt.clone()
    context_len = model.cfg.context_length

    for _ in range(max_new_tokens):
        x = out[:, -context_len:]
        logits = model(x)
        # Last position's distribution
        logits = logits[:, -1, :] / max(temperature, 1e-8)

        # Top-k filtering
        if top_k > 0:
            v, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        out = torch.cat([out, next_tok], dim=1)

    return out
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: all 10 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add pretrain_utils.py tests/test_pretrain_utils.py
git commit -m "Stage 2: temperature + top-k generation for in-training samples"
```

---

## Task 15: Checkpoint Save / Load

**Files:**
- Modify: `pretrain_utils.py`
- Modify: `tests/test_pretrain_utils.py`

Two functions: `save_checkpoint(model, optimizer, step, config, best_val_loss, path)` writes the dict; `load_checkpoint(path, model, optimizer)` restores state and returns `(step, best_val_loss)`. Format matches DESIGN_2.

- [ ] **Step 1: Add tests**

Append to `tests/test_pretrain_utils.py`:

```python
from dataclasses import asdict

from pretrain_utils import save_checkpoint, load_checkpoint


def test_save_and_load_checkpoint_round_trip(tmp_path):
    cfg = PretrainConfig(
        vocab_size=64, context_length=8, embed_dim=16, n_layers=1,
        n_heads=2, ffn_dim=32, dropout=0.0,
    )
    model = Transformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # Step the optimizer so its state is non-trivial
    x = torch.randint(0, 64, (2, 4))
    y = model(x).sum()
    y.backward()
    optimizer.step()

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=42,
        config=cfg,
        best_val_loss=2.5,
        path=str(ckpt_path),
        tokenizer_path="checkpoints/tokenizer.json",
    )
    assert ckpt_path.exists()

    # Build a fresh model and optimizer, load the checkpoint
    model2 = Transformer(cfg)
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
    step, best = load_checkpoint(str(ckpt_path), model2, optimizer2)

    assert step == 42
    assert best == 2.5
    # Weights should match
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: 1 new test FAILS with `ImportError: cannot import name 'save_checkpoint'`.

- [ ] **Step 3: Implement checkpoint I/O**

Append to `pretrain_utils.py`:

```python
from dataclasses import asdict
from pathlib import Path


def save_checkpoint(
    model,
    optimizer,
    step: int,
    config,
    best_val_loss: float,
    path: str,
    tokenizer_path: str,
) -> None:
    """Write a checkpoint dict to disk per DESIGN_2 format."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "config": asdict(config),
            "tokenizer_path": tokenizer_path,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model,
    optimizer,
) -> tuple[int, float]:
    """Restore model and optimizer state from a checkpoint.

    Returns (step, best_val_loss). Caller is responsible for the model
    architecture matching the one in the checkpoint.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt["step"], ckpt["best_val_loss"]
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: all 11 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add pretrain_utils.py tests/test_pretrain_utils.py
git commit -m "Stage 2: checkpoint save/load with full state"
```

---

## Task 16: Train and Evaluate Step Functions

**Files:**
- Modify: `pretrain_utils.py`
- Modify: `tests/test_pretrain_utils.py`

`do_train_step` runs one optimizer step (with grad accumulation, grad clipping). `evaluate` runs `eval_iters` mini-batches of validation loss and returns the mean.

- [ ] **Step 1: Add tests**

Append to `tests/test_pretrain_utils.py`:

```python
from data_utils import get_batch
from pretrain_utils import do_train_step, evaluate


def test_do_train_step_decreases_loss_on_overfit():
    """One step on a tiny corpus, then check that a second forward pass
    shows lower loss on the same batch (i.e., the optimizer actually
    moved the weights in the right direction)."""
    torch.manual_seed(0)
    cfg = PretrainConfig(
        vocab_size=64, context_length=16, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
        batch_size=4, grad_accum_steps=1, grad_clip=1.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    optimizer = build_optimizer(
        model, learning_rate=1e-3, weight_decay=0.0, betas=(0.9, 0.95),
    )

    tokens = torch.randint(0, 64, (10000,), dtype=torch.int64)

    # Get a fixed batch and compute initial loss
    torch.manual_seed(1)
    x, y = get_batch(tokens, batch_size=4, context_length=16, device="cpu")
    initial_logits = model(x)
    initial_loss = nn.functional.cross_entropy(
        initial_logits.view(-1, 64), y.view(-1),
    )

    # Run several optimizer steps on the SAME batch to overfit
    for _ in range(20):
        do_train_step(
            model=model, optimizer=optimizer, cfg=cfg, tokens=tokens,
            device="cpu", batches_override=(x, y),
        )

    final_logits = model(x)
    final_loss = nn.functional.cross_entropy(
        final_logits.view(-1, 64), y.view(-1),
    )
    assert final_loss.item() < initial_loss.item() - 0.5, (
        f"loss did not drop: {initial_loss.item()} -> {final_loss.item()}"
    )


def test_evaluate_returns_mean_loss():
    cfg = PretrainConfig(
        vocab_size=64, context_length=16, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
        eval_iters=3,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    val_tokens = torch.randint(0, 64, (1000,), dtype=torch.int64)

    val_loss = evaluate(model, val_tokens, cfg, device="cpu")
    # Random init on random tokens: loss is around log(vocab_size) = 4.16
    assert 3.0 < val_loss < 6.0
    assert isinstance(val_loss, float)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: 2 new tests FAIL with `ImportError: cannot import name 'do_train_step'`.

- [ ] **Step 3: Implement step + evaluate**

Append to `pretrain_utils.py`:

```python
from data_utils import get_batch


def do_train_step(
    model,
    optimizer,
    cfg,
    tokens: torch.Tensor,
    device: str,
    batches_override=None,
) -> tuple[float, float]:
    """One optimizer step with gradient accumulation and clipping.

    Returns (loss_value, grad_norm). The loss is the average across the
    accumulated micro-batches.

    `batches_override`: for tests, a pre-fetched (x, y) tuple to use
    instead of sampling. When set, grad_accum_steps is forced to 1.
    """
    model.train()
    optimizer.zero_grad()
    accum_loss = 0.0
    n_accum = 1 if batches_override is not None else cfg.grad_accum_steps

    for _ in range(n_accum):
        if batches_override is not None:
            x, y = batches_override
        else:
            x, y = get_batch(tokens, cfg.batch_size, cfg.context_length, device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, cfg.vocab_size), y.view(-1),
        )
        accum_loss += loss.item()
        (loss / n_accum).backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    optimizer.step()
    return accum_loss / n_accum, grad_norm.item()


@torch.no_grad()
def evaluate(model, val_tokens: torch.Tensor, cfg, device: str) -> float:
    """Run cfg.eval_iters validation batches; return mean cross-entropy."""
    model.eval()
    losses: list[float] = []
    for _ in range(cfg.eval_iters):
        x, y = get_batch(val_tokens, cfg.batch_size, cfg.context_length, device)
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, cfg.vocab_size), y.view(-1),
        )
        losses.append(loss.item())
    return float(sum(losses) / len(losses))
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_pretrain_utils.py -v`
Expected: all 13 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add pretrain_utils.py tests/test_pretrain_utils.py
git commit -m "Stage 2: do_train_step and evaluate"
```

---

## Task 17: Main Entrypoint Script

**Files:**
- Create: `2_pretrain.py`

The CLI entrypoint. Argparse for `--seed`, `--device`, `--resume`. Orchestrates: seed, encode prose if not cached, build model, build optimizer, training loop with periodic logging / eval / sample / save.

- [ ] **Step 1: Write `2_pretrain.py`**

Create `/Users/dan.neciu/projects/react-llm/2_pretrain.py`:

```python
#!/usr/bin/env python3
"""Stage 2: Pretrain the base transformer on data/prose.jsonl.

Usage:
    python 2_pretrain.py
    python 2_pretrain.py --device cpu
    python 2_pretrain.py --resume   # continue from checkpoints/base.pt

Long-running (~18-30 hours on M-series Mac). Resumable: rerun with
--resume to continue from the last checkpoint (saved every 2000 steps).
"""
import argparse
import math
import os
import random

import numpy as np
import torch
from tokenizers import Tokenizer

from data_utils import split_train_val
from model import Transformer
from pretrain_config import PretrainConfig
from pretrain_utils import (
    build_optimizer,
    cosine_lr_with_warmup,
    do_train_step,
    evaluate,
    generate,
    load_checkpoint,
    save_checkpoint,
)


SAMPLE_PROMPT = "useEffect is a React hook that"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: pretrain base transformer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (mps/cpu/cuda); auto-detected if omitted.",
    )
    p.add_argument("--resume", action="store_true",
                   help="Resume from checkpoints/base.pt if it exists.")
    return p.parse_args()


def pick_device(override: str | None) -> str:
    if override is not None:
        return override
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    args = parse_args()
    cfg = PretrainConfig(seed=args.seed)
    device = pick_device(args.device)

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    print(f"Stage 2: pretrain base transformer")
    print(f"  device:       {device}")
    print(f"  vocab_size:   {cfg.vocab_size}")
    print(f"  context_len:  {cfg.context_length}")
    print(f"  layers:       {cfg.n_layers} x ({cfg.embed_dim} embed, {cfg.n_heads} heads, {cfg.ffn_dim} ffn)")
    print(f"  effective_bs: {cfg.batch_size * cfg.grad_accum_steps}")
    print(f"  max_steps:    {cfg.max_steps}")
    print(f"  lr:           {cfg.learning_rate} -> {cfg.min_learning_rate} (cosine, warmup {cfg.warmup_steps})")
    print()

    # Encode (or load cached) train + val tokens
    print("loading tokens...")
    train_tokens, val_tokens = split_train_val(
        prose_path=cfg.prose_path,
        tokenizer_path=cfg.tokenizer_path,
        train_path=cfg.train_tokens_path,
        val_path=cfg.val_tokens_path,
        val_fraction=0.05,
    )
    print(f"  train tokens: {len(train_tokens):,}")
    print(f"  val tokens:   {len(val_tokens):,}")

    # Model + optimizer
    model = Transformer(cfg).to(device)
    model.apply(model._init_weights)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params:,}")

    optimizer = build_optimizer(
        model,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
    )

    # Resume if requested
    start_step = 0
    best_val_loss = float("inf")
    if args.resume and os.path.exists(cfg.checkpoint_path):
        start_step, best_val_loss = load_checkpoint(
            cfg.checkpoint_path, model, optimizer,
        )
        start_step += 1
        print(f"  resumed from step {start_step - 1}, best_val_loss {best_val_loss:.4f}")

    # Tokenizer for in-training sampling
    tokenizer = Tokenizer.from_file(cfg.tokenizer_path)

    print("\ntraining...\n")
    nan_recovery_used = False

    for step in range(start_step, cfg.max_steps):
        # Update learning rate
        lr = cosine_lr_with_warmup(
            step, cfg.learning_rate, cfg.min_learning_rate,
            cfg.warmup_steps, cfg.max_steps,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr

        # One training step
        loss, grad_norm = do_train_step(
            model, optimizer, cfg, train_tokens, device,
        )

        # NaN watchdog
        if math.isnan(loss) or math.isinf(loss):
            if nan_recovery_used:
                raise SystemExit(
                    f"NaN loss twice in a row at step {step}. "
                    f"Recommend --device cpu and rerun."
                )
            print(f"\n!! NaN/Inf loss at step {step}, attempting recovery !!")
            start_step_recovered, best_val_loss = load_checkpoint(
                cfg.checkpoint_path, model, optimizer,
            )
            for g in optimizer.param_groups:
                g["lr"] = g["lr"] * 0.5
            nan_recovery_used = True
            print(f"   rolled back to step {start_step_recovered}, lr halved\n")
            continue
        else:
            nan_recovery_used = False  # reset on a healthy step

        # Periodic logging
        if step % cfg.log_interval == 0:
            print(f"step {step:6d} loss {loss:.4f} grad_norm {grad_norm:.4f} lr {lr:.6f}")

        # Periodic evaluation + sample
        if step % cfg.eval_interval == 0 and step > 0:
            val_loss = evaluate(model, val_tokens, cfg, device)
            prompt_ids = tokenizer.encode(SAMPLE_PROMPT).ids
            prompt = torch.tensor(
                [tokenizer.token_to_id("<bos>")] + prompt_ids,
                dtype=torch.int64,
            ).unsqueeze(0).to(device)
            sample_ids = generate(
                model, prompt, max_new_tokens=100, temperature=0.8, top_k=40,
            )
            sample_text = tokenizer.decode(sample_ids[0].tolist())
            print(f"\n--- step {step} val_loss {val_loss:.4f} ---")
            print(f"sample: {sample_text}")
            print("---\n")

            # Save best
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model, optimizer, step, cfg, best_val_loss,
                    cfg.best_checkpoint_path, cfg.tokenizer_path,
                )
                print(f"  new best val_loss {best_val_loss:.4f}, saved to {cfg.best_checkpoint_path}\n")

        # Periodic checkpointing
        if step % cfg.save_interval == 0 and step > 0:
            save_checkpoint(
                model, optimizer, step, cfg, best_val_loss,
                cfg.checkpoint_path, cfg.tokenizer_path,
            )

    # Final save
    save_checkpoint(
        model, optimizer, cfg.max_steps - 1, cfg, best_val_loss,
        cfg.checkpoint_path, cfg.tokenizer_path,
    )
    print(f"\ndone. best val_loss {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify --help works**

Run: `cd /Users/dan.neciu/projects/react-llm && source .venv/bin/activate && python 2_pretrain.py --help`
Expected: usage with `--seed`, `--device`, `--resume` flags. Exits 0.

- [ ] **Step 3: Commit**

```bash
git add 2_pretrain.py
git commit -m "Stage 2: main entrypoint with training loop, NaN watchdog, and checkpointing"
```

---

## Task 18: End-to-End Smoke Test

**Files:**
- Create: `tests/test_pretrain_smoke.py`

Tiny model + tiny corpus + ~100 steps. Validates the entire pipeline runs without crashing and that loss drops below the random-init baseline. Does NOT call the entrypoint script (avoids subprocess complexity); calls the same code path the entrypoint does.

- [ ] **Step 1: Write the smoke test**

Create `/Users/dan.neciu/projects/react-llm/tests/test_pretrain_smoke.py`:

```python
"""End-to-end smoke for Stage 2: train a tiny model on a tiny corpus for
~100 steps; assert loss drops well below random-init baseline."""
import json
import math

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from data_utils import split_train_val
from model import Transformer
from pretrain_config import PretrainConfig
from pretrain_utils import build_optimizer, cosine_lr_with_warmup, do_train_step


REACT_PROSE = [
    "useState is a React hook that lets a component remember a value between renders.",
    "useEffect runs code after a component renders.",
    "useMemo stores the result of a calculation between renders.",
    "useCallback stores a function between renders.",
    "useRef stores a value that persists between renders.",
    "Props are values passed from a parent component to a child component.",
    "React.memo wraps a component to stop it from re-rendering.",
    "Lifting state up means moving state to a parent component.",
    "A key prop helps React tell apart items in a list.",
    "Conditional rendering shows different output based on state or props.",
]


def _build_tiny_tokenizer(path: str, vocab_size: int = 1024) -> None:
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([s for s in REACT_PROSE for _ in range(20)], trainer=trainer)
    tok.save(path)


def test_pretrain_smoke_loss_drops(tmp_path):
    """Train 200 steps on a tiny corpus; expect loss well below ln(vocab)."""
    torch.manual_seed(0)

    # Tiny tokenizer
    tok_path = tmp_path / "tok.json"
    _build_tiny_tokenizer(str(tok_path), vocab_size=512)

    # Tiny prose corpus: 200 lines of synthetic React content
    prose_path = tmp_path / "prose.jsonl"
    with open(prose_path, "w") as f:
        for _ in range(20):
            for text in REACT_PROSE:
                f.write(json.dumps({"text": text}) + "\n")

    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"
    train_tokens, val_tokens = split_train_val(
        prose_path=str(prose_path),
        tokenizer_path=str(tok_path),
        train_path=str(train_path),
        val_path=str(val_path),
    )

    # Tiny model — 4 layers, 64 dim, 2 heads
    cfg = PretrainConfig(
        vocab_size=512, context_length=32, embed_dim=64, n_layers=4,
        n_heads=2, ffn_dim=128, dropout=0.0,
        batch_size=8, grad_accum_steps=1, max_steps=200, warmup_steps=20,
        learning_rate=3e-3, min_learning_rate=3e-4, grad_clip=1.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    optimizer = build_optimizer(
        model, cfg.learning_rate, cfg.weight_decay, (cfg.beta1, cfg.beta2),
    )

    initial_loss = math.log(cfg.vocab_size)  # uniform-distribution baseline

    last_loss = float("inf")
    for step in range(cfg.max_steps):
        lr = cosine_lr_with_warmup(
            step, cfg.learning_rate, cfg.min_learning_rate,
            cfg.warmup_steps, cfg.max_steps,
        )
        for g in optimizer.param_groups:
            g["lr"] = lr
        loss, _ = do_train_step(model, optimizer, cfg, train_tokens, device="cpu")
        last_loss = loss

    # 200 steps on 200 lines of repeating prose: should overfit substantially
    print(f"smoke final loss: {last_loss:.4f} (initial: {initial_loss:.4f})")
    assert last_loss < initial_loss - 1.0, (
        f"loss did not drop enough: {initial_loss:.4f} -> {last_loss:.4f}"
    )
```

- [ ] **Step 2: Run the smoke test**

Run: `cd /Users/dan.neciu/projects/react-llm && source .venv/bin/activate && pytest tests/test_pretrain_smoke.py -v -s`
Expected: PASS. Loss should drop from ~6.2 (ln(512)) to under 5.

- [ ] **Step 3: Run the full test suite**

Run: `pytest -v 2>&1 | tail -10`
Expected: all tests pass — model + data_utils + pretrain_utils + smoke + every Stage 0/1 test.

- [ ] **Step 4: Commit**

```bash
git add tests/test_pretrain_smoke.py
git commit -m "Stage 2: end-to-end pretraining smoke test"
```

---

## Task 19: Live Run on Real Prose

This is the long task. Generates the actual `checkpoints/base_best.pt` artifact every later stage will load.

**Files:** none (read-only verification + artifact creation)

- [ ] **Step 1: Confirm Stage 0 + Stage 1 artifacts exist**

Run:

```bash
ls -la data/prose.jsonl checkpoints/tokenizer.json
wc -l data/prose.jsonl
```

Expected: prose.jsonl ~25MB / 100K lines, tokenizer.json ~550KB. If either is missing, run the previous stages first.

- [ ] **Step 2: Encode the corpus (once)**

Token encoding is its own initial step before the training loop. We can do it standalone to verify it works before committing to the long run:

```bash
source .venv/bin/activate
python -c "
from pretrain_config import PretrainConfig
from data_utils import split_train_val
cfg = PretrainConfig()
train, val = split_train_val(
    prose_path=cfg.prose_path,
    tokenizer_path=cfg.tokenizer_path,
    train_path=cfg.train_tokens_path,
    val_path=cfg.val_tokens_path,
    val_fraction=0.05,
)
print(f'train tokens: {len(train):,}')
print(f'val tokens: {len(val):,}')
"
```

Expected: prints train ~5.5M tokens, val ~300K tokens (varies a bit). Cached to `data/prose_tokens.pt` and `data/val_tokens.pt`.

- [ ] **Step 3: Kick off the long run**

```bash
python 2_pretrain.py 2>&1 | tee /tmp/pretrain.log
```

Pipe to `tee` so the full log is captured for later plotting. Expected runtime: 18–30 hours on an M-series Mac.

What to watch for in the first hour:
- Step 0 loss should be near `ln(8192) = 9.01`
- By step 1000 (warmup end) loss drops to ~5
- By step 5000 loss is around 3.5-4
- Sample completions go from gibberish to recognizable English

- [ ] **Step 4: Monitor periodic checks**

Every `eval_interval=500` steps the script prints val_loss + a 100-token completion of `"useEffect is a React hook that"`. Read the samples — they're a clearer signal than the loss number.

Expected progression:
- Around step 5000: real words but no sentence structure
- Around step 15000: recognizable React-flavored sentences
- Around step 30000+: coherent paragraphs that look like the training data

If loss plateaus above 3.0 after step 5000, abort and debug — likely a bad data load, broken tokenizer, or architecture bug.

- [ ] **Step 5: Handle NaN recovery if it happens**

The script's NaN watchdog will roll back to the last checkpoint and halve the LR. If it happens twice in a row, the script aborts with `SystemExit`. In that case, restart with `--device cpu`:

```bash
python 2_pretrain.py --resume --device cpu
```

CPU is roughly 5-10x slower than MPS but doesn't have the NaN issue.

- [ ] **Step 6: Verify the final artifact**

After the run completes:

```bash
ls -la checkpoints/base_best.pt checkpoints/base.pt
python -c "
import torch
ckpt = torch.load('checkpoints/base_best.pt', map_location='cpu', weights_only=False)
print('best step:', ckpt['step'])
print('best val_loss:', ckpt['best_val_loss'])
print('config:', ckpt['config'])
"
```

Expected: `best_val_loss` somewhere in the 1.8–2.5 range (per DESIGN_2's "coherent paragraphs around loss 1.8–2.2" target). The state dict is the trained weights.

- [ ] **Step 7: No commit needed — checkpoints are gitignored**

`checkpoints/*.pt` is excluded by `.gitignore`. The artifact lives only on the local disk.

- [ ] **Step 8: Stop here for review**

Stage 2 is complete when:
- `checkpoints/base_best.pt` exists
- The validation loss is plausible (under ~3.0)
- The sample output at the end of the log looks like coherent React prose

Stage 3 (SFT) loads `checkpoints/base_best.pt` as its starting point.

---

## What "Done" Looks Like

After Task 18 passes, the code is functionally complete: `python 2_pretrain.py` will run end-to-end without crashing on any input it's given. After Task 19, the actual model weights are on disk, ready for Stage 3.

The README budgeted 18-30 hours for this stage. That's the wall-clock target for the live run. Test runs (Tasks 1-18) should each finish in seconds to minutes, with the smoke test being the longest at ~30 seconds.
