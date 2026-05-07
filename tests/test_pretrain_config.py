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
