from gen_prompts import (
    DPO_SYSTEM,
    DPO_USER_TEMPLATE,
    PROSE_SYSTEM,
    PROSE_USER_TEMPLATE,
    SFT_SYSTEM,
    SFT_USER_TEMPLATE,
)


def test_system_prompts_are_static_strings():
    # System prompts must NOT contain template placeholders — caching depends on
    # the exact bytes being identical across all calls of the same type.
    for name, prompt in [
        ("PROSE_SYSTEM", PROSE_SYSTEM),
        ("SFT_SYSTEM", SFT_SYSTEM),
        ("DPO_SYSTEM", DPO_SYSTEM),
    ]:
        assert "{N}" not in prompt, f"{name} contains {{N}} — breaks caching"
        assert "{TOPIC}" not in prompt, f"{name} contains {{TOPIC}} — breaks caching"
        assert "{topic}" not in prompt, f"{name} contains {{topic}} — breaks caching"


def test_system_prompts_have_substantive_content():
    # Sanity check: each system prompt should be substantial (constraints, vocabulary, etc.)
    assert len(PROSE_SYSTEM) > 500
    assert len(SFT_SYSTEM) > 500
    assert len(DPO_SYSTEM) > 500


def test_prose_user_template_renders():
    rendered = PROSE_USER_TEMPLATE.format(n=10, topic="useState")
    assert "10" in rendered
    assert "useState" in rendered


def test_sft_user_template_renders():
    rendered = SFT_USER_TEMPLATE.format(n=5, topic="useEffect")
    assert "5" in rendered
    assert "useEffect" in rendered


def test_dpo_user_template_renders():
    pairs_json = '[{"question": "Q", "chosen": " A"}]'
    rendered = DPO_USER_TEMPLATE.format(pairs_json=pairs_json)
    assert pairs_json in rendered
