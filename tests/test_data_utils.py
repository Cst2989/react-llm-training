import json
import torch

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

from data_utils import encode_prose_to_tokens
from data_utils import split_train_val, get_batch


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
