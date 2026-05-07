import json

from tok_utils import iter_prose_texts


def test_iter_prose_texts_yields_text_field(tmp_path):
    p = tmp_path / "prose.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({"text": "first paragraph"}) + "\n")
        f.write(json.dumps({"text": "second paragraph"}) + "\n")
        f.write(json.dumps({"text": "third"}) + "\n")

    result = list(iter_prose_texts(str(p)))
    assert result == ["first paragraph", "second paragraph", "third"]


def test_iter_prose_texts_skips_blank_lines(tmp_path):
    p = tmp_path / "prose.jsonl"
    with open(p, "w") as f:
        f.write(json.dumps({"text": "first"}) + "\n")
        f.write("\n")  # blank line
        f.write(json.dumps({"text": "second"}) + "\n")

    result = list(iter_prose_texts(str(p)))
    assert result == ["first", "second"]


def test_iter_prose_texts_is_a_generator(tmp_path):
    """Must not load the whole file into memory."""
    import types
    p = tmp_path / "prose.jsonl"
    p.write_text(json.dumps({"text": "x"}) + "\n")

    result = iter_prose_texts(str(p))
    assert isinstance(result, types.GeneratorType)
