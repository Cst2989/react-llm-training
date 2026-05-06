from gen_postprocess import format_sft_record, format_dpo_record


def test_format_sft_record_uses_template_and_leading_space():
    rec = format_sft_record(
        question="How do I prevent re-renders?",
        answer="Wrap the component with React.memo to skip re-renders when props are unchanged.",
    )
    assert rec == {
        "prompt": "Q: How do I prevent re-renders?\nA:",
        "response": " Wrap the component with React.memo to skip re-renders when props are unchanged.",
    }


def test_format_sft_record_strips_existing_leading_space():
    # If the model's answer already has a leading space, we must not double it.
    rec = format_sft_record(question="Q?", answer=" already spaced")
    assert rec["response"] == " already spaced"


def test_format_sft_record_strips_no_space_input():
    rec = format_sft_record(question="Q?", answer="no space")
    assert rec["response"] == " no space"


def test_format_dpo_record_assembles_triple():
    rec = format_dpo_record(
        prompt="Q: How do I prevent re-renders?\nA:",
        chosen=" Wrap with React.memo.",
        rejected=" Use shouldComponentUpdate in your class component.",
    )
    assert rec == {
        "prompt": "Q: How do I prevent re-renders?\nA:",
        "chosen": " Wrap with React.memo.",
        "rejected": " Use shouldComponentUpdate in your class component.",
    }
