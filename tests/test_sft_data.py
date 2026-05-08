import json

import torch

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

from sft_data import encode_sft_record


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
    tok.train_from_iterator(
        ["Q: what is React? A: a library", "Q: what is JSX? A: html in JS"],
        trainer=trainer,
    )
    p = tmp_path / "tok.json"
    tok.save(str(p))
    return Tokenizer.from_file(str(p))


def test_encode_sft_record_shapes_and_mask(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    record = {
        "prompt": "Q: what is React?\nA:",
        "response": " a library",
    }
    input_ids, target_ids, loss_mask = encode_sft_record(record, tok)

    # All three are 1D int64 tensors of equal length
    assert input_ids.dim() == 1
    assert target_ids.dim() == 1
    assert loss_mask.dim() == 1
    assert input_ids.dtype == torch.int64
    assert target_ids.dtype == torch.int64
    assert loss_mask.dtype == torch.int64
    assert len(input_ids) == len(target_ids) == len(loss_mask)
    assert len(input_ids) > 5  # at minimum: <bos> + a few prompt tokens + a few response tokens + <eos>

    # First token is <bos>
    assert input_ids[0].item() == tok.token_to_id("<bos>")
    # Last input token is the second-to-last in the original sequence;
    # last target is <eos>
    assert target_ids[-1].item() == tok.token_to_id("<eos>")

    # The loss mask is 0 for prompt positions and 1 for response positions
    assert loss_mask[0].item() == 0  # <bos>'s next token (still prompt)
    assert loss_mask[-1].item() == 1  # response/<eos> region


def test_encode_sft_record_mask_only_covers_response(tmp_path):
    """The number of `1`s in loss_mask should equal the length of the
    response token sequence + 1 for <eos>."""
    tok = _tiny_tokenizer(tmp_path)
    record = {
        "prompt": "Q: what is React?\nA:",
        "response": " a library",
    }
    input_ids, target_ids, loss_mask = encode_sft_record(record, tok)

    response_token_count = len(tok.encode(record["response"]).ids)
    # The mask should mark response tokens + <eos>
    assert loss_mask.sum().item() == response_token_count + 1


def test_encode_sft_record_target_is_input_shifted(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    record = {
        "prompt": "Q: what is React?\nA:",
        "response": " a library",
    }
    input_ids, target_ids, loss_mask = encode_sft_record(record, tok)
    # target_ids[i] is the token the model should predict at position i,
    # which is input_ids[i+1] in the underlying sequence. Equivalently:
    # input_ids and target_ids are the same length, with target_ids
    # shifted-by-one relative to the full token sequence.
    # Concretely, if full = [<bos>, p0, p1, r0, r1, <eos>], then
    # input_ids  = [<bos>, p0, p1, r0, r1]  (last omitted)
    # target_ids = [p0, p1, r0, r1, <eos>]  (first omitted)
    assert input_ids[1:].tolist() == target_ids[:-1].tolist()


from sft_data import load_sft_records


def test_load_sft_records_splits_90_10(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    sft_path = tmp_path / "sft.jsonl"
    with open(sft_path, "w") as f:
        for i in range(100):
            f.write(json.dumps({
                "prompt": f"Q: question {i}?\nA:",
                "response": f" answer {i}",
            }) + "\n")
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    train, val = load_sft_records(
        sft_path=str(sft_path),
        tokenizer_path=str(tok_path),
        val_fraction=0.1,
        seed=42,
        context_length=256,
    )

    assert len(train) == 90
    assert len(val) == 10
    # Each entry is a (input_ids, target_ids, loss_mask) triple
    for entry in train + val:
        input_ids, target_ids, loss_mask = entry
        assert input_ids.dim() == 1
        assert len(input_ids) == len(target_ids) == len(loss_mask)


def test_load_sft_records_deterministic(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    sft_path = tmp_path / "sft.jsonl"
    with open(sft_path, "w") as f:
        for i in range(50):
            f.write(json.dumps({
                "prompt": f"Q: q{i}?\nA:",
                "response": f" a{i}",
            }) + "\n")
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    t1, v1 = load_sft_records(str(sft_path), str(tok_path), 0.1, seed=7, context_length=256)
    t2, v2 = load_sft_records(str(sft_path), str(tok_path), 0.1, seed=7, context_length=256)

    # Same seed => same split (compare first input_ids of first val record)
    assert torch.equal(v1[0][0], v2[0][0])


def test_load_sft_records_truncates_long_records(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    sft_path = tmp_path / "sft.jsonl"
    long_response = " " + ("token " * 500)  # way more than 256 tokens
    with open(sft_path, "w") as f:
        f.write(json.dumps({
            "prompt": "Q: q?\nA:",
            "response": long_response,
        }) + "\n")
        # And a short record so train+val both have something
        f.write(json.dumps({
            "prompt": "Q: q?\nA:",
            "response": " a",
        }) + "\n")
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    train, val = load_sft_records(
        str(sft_path), str(tok_path), 0.1, seed=42, context_length=64,
    )
    # All records should be at most 64 tokens (context_length) long
    for input_ids, _, _ in train + val:
        assert len(input_ids) <= 64


from sft_data import get_sft_batch


def test_get_sft_batch_pads_to_max_in_batch(tmp_path):
    """Three records of different lengths get padded to the max length
    in the batch."""
    tok = _tiny_tokenizer(tmp_path)
    pad_id = tok.token_to_id("<pad>")

    # Build three encoded records of varying lengths
    a = (torch.tensor([1, 2, 3], dtype=torch.int64),
         torch.tensor([2, 3, 4], dtype=torch.int64),
         torch.tensor([0, 1, 1], dtype=torch.int64))
    b = (torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64),
         torch.tensor([2, 3, 4, 5, 6], dtype=torch.int64),
         torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64))
    c = (torch.tensor([1, 2], dtype=torch.int64),
         torch.tensor([2, 3], dtype=torch.int64),
         torch.tensor([0, 1], dtype=torch.int64))

    records = [a, b, c]

    torch.manual_seed(1)
    input_ids, target_ids, loss_mask = get_sft_batch(
        records, batch_size=3, pad_id=pad_id, device="cpu",
    )

    # All three are (3, 5) — batched on dim 0, padded to max length 5
    assert input_ids.shape == (3, 5)
    assert target_ids.shape == (3, 5)
    assert loss_mask.shape == (3, 5)
    # Padded positions in inputs/targets are pad_id; mask is 0
    # Find which row had the longest sequence (length 5) — only one of three
    long_rows = [i for i in range(3) if (input_ids[i] != pad_id).sum().item() == 5]
    short_rows = [i for i in range(3) if i not in long_rows]
    for r in short_rows:
        # The right-hand padding positions should be pad_id
        original_len = (input_ids[r] != pad_id).sum().item()
        assert (loss_mask[r, original_len:] == 0).all()


def test_get_sft_batch_dtypes_and_device():
    pad_id = 0
    records = [(
        torch.tensor([1, 2, 3], dtype=torch.int64),
        torch.tensor([2, 3, 4], dtype=torch.int64),
        torch.tensor([0, 1, 1], dtype=torch.int64),
    )]
    input_ids, target_ids, loss_mask = get_sft_batch(
        records, batch_size=1, pad_id=pad_id, device="cpu",
    )
    assert input_ids.dtype == torch.int64
    assert target_ids.dtype == torch.int64
    assert loss_mask.dtype == torch.int64
