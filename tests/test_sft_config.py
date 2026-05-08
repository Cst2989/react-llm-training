from sft_config import SFTConfig


def test_defaults_match_design():
    cfg = SFTConfig()
    # Architecture (inherited from pretraining; defaults must match)
    assert cfg.vocab_size == 8192
    assert cfg.context_length == 256
    assert cfg.embed_dim == 256
    assert cfg.n_layers == 8
    assert cfg.n_heads == 8
    assert cfg.ffn_dim == 1024
    assert cfg.dropout == 0.0  # Off for SFT

    # Training
    assert cfg.batch_size == 16
    assert cfg.grad_accum_steps == 8
    assert cfg.epochs == 3
    assert cfg.learning_rate == 3e-5
    assert cfg.min_learning_rate == 3e-6
    assert cfg.warmup_steps == 100
    assert cfg.weight_decay == 0.01
    assert cfg.grad_clip == 1.0
    assert cfg.beta1 == 0.9
    assert cfg.beta2 == 0.95

    # Logging
    assert cfg.eval_interval == 200
    assert cfg.log_interval == 10
    assert cfg.save_interval == 500


def test_effective_batch_is_128():
    cfg = SFTConfig()
    assert cfg.batch_size * cfg.grad_accum_steps == 128


def test_io_paths():
    cfg = SFTConfig()
    assert cfg.sft_data_path == "data/sft.jsonl"
    assert cfg.tokenizer_path == "checkpoints/tokenizer.json"
    assert cfg.base_checkpoint_path == "checkpoints/base_best.pt"
    assert cfg.checkpoint_path == "checkpoints/sft.pt"
    assert cfg.best_checkpoint_path == "checkpoints/sft_best.pt"
