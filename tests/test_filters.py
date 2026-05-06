from gen_filters import paragraph_length_ok, qa_length_ok, vocabulary_ok
from gen_filters import format_ok, validate_paragraph, validate_qa


def test_paragraph_length_accepts_in_range():
    text = "useState is a React hook. It returns a value and a setter. " * 2
    assert paragraph_length_ok(text)


def test_paragraph_length_rejects_too_short():
    assert not paragraph_length_ok("Short.")


def test_paragraph_length_rejects_too_long():
    long_text = "useState is a React hook. " * 50  # well over 500 chars
    assert not paragraph_length_ok(long_text)


def test_paragraph_length_boundaries():
    # 50 chars should pass, 49 should fail
    assert not paragraph_length_ok("a" * 49)
    assert paragraph_length_ok("a" * 50)
    assert paragraph_length_ok("a" * 500)
    assert not paragraph_length_ok("a" * 501)


def test_qa_length_accepts_normal():
    q = "What is useState?"
    a = "useState is a React hook that lets a component remember a value between renders."
    assert qa_length_ok(q, a)


def test_qa_length_rejects_answer_shorter_than_question():
    q = "How do I prevent a component from re-rendering when props have not changed and the state stays the same?"
    a = "Use memo."
    assert not qa_length_ok(q, a)


def test_qa_length_rejects_answer_too_long():
    q = "What is useState?"
    a = "x" * 601
    assert not qa_length_ok(q, a)


def test_vocabulary_accepts_clean_text():
    assert vocabulary_ok("useState is a React hook for component state.")


def test_vocabulary_rejects_banlisted_word():
    assert not vocabulary_ok("You can leverage useState to manage state.")
    assert not vocabulary_ok("useState lets you utilize component state.")
    assert not vocabulary_ok("This is a robust solution.")


def test_vocabulary_case_insensitive():
    assert not vocabulary_ok("Leverage useState.")
    assert not vocabulary_ok("UTILIZE useState.")


def test_vocabulary_only_matches_whole_words():
    # "lets" should not falsely match the banlisted "let's"
    assert vocabulary_ok("useState lets you store values.")
    # The phrase "let's" is banlisted
    assert not vocabulary_ok("let's look at useState.")


def test_vocabulary_rejects_phrases():
    assert not vocabulary_ok("In this article we cover useState.")
    assert not vocabulary_ok("As mentioned, useState returns a tuple.")


def test_vocabulary_rejects_inflected_forms():
    """Banlist should match common inflections - the design's intent is to
    exclude these LLM-cliche words in any grammatical form, not just the lemma."""
    # Inflections of "leverage"
    assert not vocabulary_ok("Many devs leveraged useState in 2023.")
    assert not vocabulary_ok("This pattern leverages context.")
    assert not vocabulary_ok("By leveraging useMemo we avoid recomputes.")
    # Inflections of "utilize"
    assert not vocabulary_ok("React components utilize hooks.")
    assert not vocabulary_ok("Components utilizing hooks are common.")
    assert not vocabulary_ok("This shows the utilization of useEffect.")
    # Inflections of "robust" / "comprehensive" / "seamlessly"
    assert not vocabulary_ok("This is robustly designed.")
    assert not vocabulary_ok("It is comprehensively documented.")
    assert not vocabulary_ok("The integration is seamless.")


def test_format_accepts_plain_text():
    assert format_ok("useState is a React hook.")


def test_format_rejects_markdown_fences():
    assert not format_ok("Use ```useState()``` to get state.")
    assert not format_ok("```js\nuseState()\n```")


def test_format_rejects_html():
    assert not format_ok("Use <code>useState</code> for state.")
    assert not format_ok("State is <b>important</b>.")


def test_format_rejects_non_ascii_quotes():
    # Smart quotes
    assert not format_ok("useState is a “hook”.")
    assert not format_ok("It’s a hook.")


def test_validate_paragraph_combines_all_filters():
    good = "useState is a React hook. It lets a component remember a value between renders. The setter triggers a re-render."
    ok, reason = validate_paragraph(good)
    assert ok, reason

    too_short, reason = validate_paragraph("Short.")
    assert not too_short
    assert "length" in reason.lower()

    bad_vocab, reason = validate_paragraph(
        "useState lets you leverage component state. " * 2
    )
    assert not bad_vocab
    assert "vocab" in reason.lower()

    bad_format, reason = validate_paragraph(
        "useState is a hook ```js\nuseState()\n``` for state, used widely in React apps."
    )
    assert not bad_format
    assert "format" in reason.lower()


def test_validate_qa_combines_all_filters():
    q = "What is useState?"
    a = "useState is a React hook that returns a value and a setter function for that value."
    ok, reason = validate_qa(q, a)
    assert ok, reason

    bad_a = "leverage useState in your component for state management benefits."
    not_ok, reason = validate_qa(q, bad_a)
    assert not not_ok
