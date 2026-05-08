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
