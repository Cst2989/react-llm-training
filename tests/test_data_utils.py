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
