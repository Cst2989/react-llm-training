import pytest

from gen_response import ResponseParseError, extract_json_array


def test_extract_clean_array():
    text = '["first paragraph", "second paragraph", "third"]'
    result = extract_json_array(text)
    assert result == ["first paragraph", "second paragraph", "third"]


def test_extract_array_of_objects():
    text = '[{"question": "Q1", "answer": "A1"}, {"question": "Q2", "answer": "A2"}]'
    result = extract_json_array(text)
    assert len(result) == 2
    assert result[0]["question"] == "Q1"


def test_extract_strips_markdown_fences():
    text = "```json\n[\"a\", \"b\"]\n```"
    assert extract_json_array(text) == ["a", "b"]


def test_extract_strips_bare_fences():
    text = "```\n[\"a\", \"b\"]\n```"
    assert extract_json_array(text) == ["a", "b"]


def test_extract_with_leading_text():
    text = 'Here is the array: ["a", "b"]'
    assert extract_json_array(text) == ["a", "b"]


def test_extract_with_trailing_text():
    text = '["a", "b"] (that\'s the array)'
    assert extract_json_array(text) == ["a", "b"]


def test_extract_raises_on_no_array():
    with pytest.raises(ResponseParseError):
        extract_json_array("Sorry, I cannot generate that.")


def test_extract_raises_on_malformed():
    with pytest.raises(ResponseParseError):
        extract_json_array('["a", "b"')  # missing close bracket
