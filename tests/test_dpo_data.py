import json

import torch

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

from dpo_data import encode_dpo_record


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
