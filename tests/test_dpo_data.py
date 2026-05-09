import json

import torch

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

from dpo_data import encode_dpo_record, load_dpo_records
from dpo_data import get_dpo_batch


def _tiny_tokenizer(tmp_path):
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
        ["Q: useState? A: a hook", "Q: useEffect? A: another hook",
         "Q: bad? A: wrong answer here"],
        trainer=trainer,
    )
    p = tmp_path / "tok.json"
    tok.save(str(p))
    return Tokenizer.from_file(str(p))


def test_encode_dpo_record_returns_two_sequences(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    record = {
        "prompt": "Q: useState?\nA:",
        "chosen": " a React hook",
        "rejected": " a wrong answer that is also longer",
    }
    chosen_ids, chosen_mask, rejected_ids, rejected_mask = encode_dpo_record(record, tok)

    # Both are 1D int64 tensors
    for t in (chosen_ids, chosen_mask, rejected_ids, rejected_mask):
        assert t.dim() == 1
        assert t.dtype == torch.int64

    # Each sequence starts with <bos> and ends with <eos>
    bos = tok.token_to_id("<bos>")
    eos = tok.token_to_id("<eos>")
    assert chosen_ids[0].item() == bos
    assert chosen_ids[-1].item() == eos
    assert rejected_ids[0].item() == bos
    assert rejected_ids[-1].item() == eos

    # The masks have the same length as their sequences
    assert len(chosen_mask) == len(chosen_ids)
    assert len(rejected_mask) == len(rejected_ids)


def test_encode_dpo_record_mask_only_covers_response(tmp_path):
    """The number of `1`s in each mask should equal response_token_count + 1
    (for <eos>). Prompt tokens and <bos> are 0."""
    tok = _tiny_tokenizer(tmp_path)
    record = {
        "prompt": "Q: useState?\nA:",
        "chosen": " a React hook",
        "rejected": " wrong",
    }
    _, chosen_mask, _, rejected_mask = encode_dpo_record(record, tok)
    chosen_response_count = len(tok.encode(record["chosen"]).ids)
    rejected_response_count = len(tok.encode(record["rejected"]).ids)
    assert chosen_mask.sum().item() == chosen_response_count + 1
    assert rejected_mask.sum().item() == rejected_response_count + 1
    # First positions are 0 (prompt + <bos>); last position is 1 (<eos>).
    assert chosen_mask[0].item() == 0
    assert chosen_mask[-1].item() == 1
    assert rejected_mask[0].item() == 0
    assert rejected_mask[-1].item() == 1


def test_encode_dpo_record_chosen_and_rejected_have_same_prompt_prefix(tmp_path):
    """The first <bos> + prompt tokens must be identical between chosen
    and rejected — they share the same prompt."""
    tok = _tiny_tokenizer(tmp_path)
    record = {
        "prompt": "Q: useState?\nA:",
        "chosen": " a React hook",
        "rejected": " wrong",
    }
    chosen_ids, _, rejected_ids, _ = encode_dpo_record(record, tok)
    # Find the prefix length (1 + prompt_token_count) and compare
    prompt_token_count = len(tok.encode(record["prompt"]).ids)
    prefix_len = 1 + prompt_token_count
    assert chosen_ids[:prefix_len].tolist() == rejected_ids[:prefix_len].tolist()


def test_load_dpo_records_splits_90_10(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    dpo_path = tmp_path / "dpo.jsonl"
    with open(dpo_path, "w") as f:
        for i in range(100):
            f.write(json.dumps({
                "prompt": f"Q: question {i}?\nA:",
                "chosen": f" good answer {i}",
                "rejected": f" bad answer {i}",
            }) + "\n")
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    train, val = load_dpo_records(
        dpo_path=str(dpo_path),
        tokenizer_path=str(tok_path),
        val_fraction=0.1,
        seed=42,
        context_length=256,
    )
    assert len(train) == 90
    assert len(val) == 10
    for entry in train + val:
        c_ids, c_mask, r_ids, r_mask = entry
        assert len(c_ids) == len(c_mask)
        assert len(r_ids) == len(r_mask)


def test_load_dpo_records_deterministic(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    dpo_path = tmp_path / "dpo.jsonl"
    with open(dpo_path, "w") as f:
        for i in range(50):
            f.write(json.dumps({
                "prompt": f"Q: q{i}?\nA:",
                "chosen": f" c{i}",
                "rejected": f" r{i}",
            }) + "\n")
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    t1, v1 = load_dpo_records(str(dpo_path), str(tok_path), 0.1, seed=7, context_length=256)
    t2, v2 = load_dpo_records(str(dpo_path), str(tok_path), 0.1, seed=7, context_length=256)
    assert torch.equal(v1[0][0], v2[0][0])


def test_load_dpo_records_truncates_long(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    dpo_path = tmp_path / "dpo.jsonl"
    long_text = " " + ("token " * 500)
    with open(dpo_path, "w") as f:
        f.write(json.dumps({
            "prompt": "Q: q?\nA:", "chosen": long_text, "rejected": " short",
        }) + "\n")
        f.write(json.dumps({
            "prompt": "Q: q?\nA:", "chosen": " c", "rejected": " r",
        }) + "\n")
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    train, val = load_dpo_records(
        str(dpo_path), str(tok_path), 0.1, seed=42, context_length=64,
    )
    for c_ids, _, r_ids, _ in train + val:
        assert len(c_ids) <= 64
        assert len(r_ids) <= 64


def test_get_dpo_batch_pads_chosen_and_rejected_independently(tmp_path):
    tok = _tiny_tokenizer(tmp_path)
    pad_id = tok.token_to_id("<pad>")

    # record A: chosen len 4, rejected len 6
    a = (
        torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64),
        torch.tensor([0, 0, 1, 1, 1, 1], dtype=torch.int64),
    )
    # record B: chosen len 5, rejected len 3
    b = (
        torch.tensor([1, 2, 3, 4, 5], dtype=torch.int64),
        torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64),
        torch.tensor([1, 2, 3], dtype=torch.int64),
        torch.tensor([0, 1, 1], dtype=torch.int64),
    )
    records = [a, b]

    torch.manual_seed(0)
    c_ids, c_mask, r_ids, r_mask = get_dpo_batch(
        records, batch_size=2, pad_id=pad_id, device="cpu",
    )

    # Chosen padded to its max (5), rejected padded to its max (6).
    assert c_ids.shape == (2, 5)
    assert c_mask.shape == (2, 5)
    assert r_ids.shape == (2, 6)
    assert r_mask.shape == (2, 6)


def test_get_dpo_batch_dtypes():
    pad_id = 0
    records = [(
        torch.tensor([1, 2, 3], dtype=torch.int64),
        torch.tensor([0, 1, 1], dtype=torch.int64),
        torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        torch.tensor([0, 0, 1, 1], dtype=torch.int64),
    )]
    out = get_dpo_batch(records, batch_size=1, pad_id=pad_id, device="cpu")
    for t in out:
        assert t.dtype == torch.int64
