from gen_filters import paragraph_length_ok, qa_length_ok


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
