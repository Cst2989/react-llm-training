"""End-to-end smoke for Stage 5: build a tiny model + tokenizer, save as
a checkpoint, then load via load_for_chat and stream-generate text."""
import torch

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from chat_utils import load_for_chat, stream_generate
from model import Transformer
from pretrain_config import PretrainConfig
from pretrain_utils import save_checkpoint


def test_chat_smoke_end_to_end(tmp_path):
    torch.manual_seed(0)

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=200,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(["Q: useState A: a hook"] * 30, trainer=trainer)
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))

    cfg = PretrainConfig(
        vocab_size=tok.get_vocab_size(), context_length=32, embed_dim=32, n_layers=2,
        n_heads=2, ffn_dim=64, dropout=0.0,
    )
    model = Transformer(cfg)
    model.apply(model._init_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        model=model, optimizer=optimizer, step=0, config=cfg,
        best_val_loss=1.0, path=str(ckpt_path),
        tokenizer_path=str(tok_path),
    )

    loaded_model, loaded_tok, _ = load_for_chat(str(ckpt_path), device="cpu")
    eos = loaded_tok.token_to_id("<eos>")

    chunks = list(stream_generate(
        loaded_model, loaded_tok,
        prompt="Q: useState\nA:",
        max_new_tokens=20,
        temperature=1.0, top_k=10, top_p=0.9,
        eos_id=eos, device="cpu",
    ))
    output = "".join(chunks)
    assert isinstance(output, str)
