from dpo_config import DPOConfig


def test_defaults_match_design():
    cfg = DPOConfig()
    # Architecture (must match SFT/pretraining)
    assert cfg.vocab_size == 8192
    assert cfg.context_length == 256
    assert cfg.embed_dim == 256
    assert cfg.n_layers == 8
    assert cfg.n_heads == 8
    assert cfg.ffn_dim == 1024
    assert cfg.dropout == 0.0

    # DPO-specific
    assert cfg.dpo_beta == 0.1

    # Training
    assert cfg.batch_size == 8
    assert cfg.grad_accum_steps == 16
    assert cfg.epochs == 1
    assert cfg.learning_rate == 5e-6
    assert cfg.min_learning_rate == 5e-7
    assert cfg.warmup_steps == 50
    assert cfg.weight_decay == 0.0
    assert cfg.grad_clip == 1.0
    assert cfg.beta1 == 0.9
    assert cfg.beta2 == 0.95

    # Logging — sized for ~17-step run
    assert cfg.log_interval == 2
    assert cfg.eval_interval == 5
    assert cfg.save_interval == 5


def test_effective_batch_is_128():
    cfg = DPOConfig()
    assert cfg.batch_size * cfg.grad_accum_steps == 128


def test_io_paths():
    cfg = DPOConfig()
    assert cfg.dpo_data_path == "data/dpo.jsonl"
    assert cfg.tokenizer_path == "checkpoints/tokenizer.json"
    assert cfg.sft_checkpoint_path == "checkpoints/sft_best.pt"
    assert cfg.checkpoint_path == "checkpoints/dpo.pt"
    assert cfg.best_checkpoint_path == "checkpoints/dpo_best.pt"
