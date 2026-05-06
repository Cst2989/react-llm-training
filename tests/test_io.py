import json
import os
import random
import tempfile
from pathlib import Path

from gen_io import append_record, count_lines, shuffle_file


def test_count_lines_missing_file_returns_zero(tmp_path):
    assert count_lines(str(tmp_path / "does_not_exist.jsonl")) == 0


def test_count_lines_counts_entries(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a":1}\n{"b":2}\n{"c":3}\n')
    assert count_lines(str(p)) == 3


def test_count_lines_ignores_blank_trailing_line(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a":1}\n{"b":2}\n')  # trailing newline produces a blank line
    assert count_lines(str(p)) == 2


def test_append_record_appends_one_per_line(tmp_path):
    p = tmp_path / "out.jsonl"
    append_record(str(p), {"text": "first"})
    append_record(str(p), {"text": "second"})
    lines = p.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == {"text": "first"}
    assert json.loads(lines[1]) == {"text": "second"}


def test_append_record_creates_parent_dir(tmp_path):
    p = tmp_path / "newdir" / "out.jsonl"
    append_record(str(p), {"text": "x"})
    assert p.exists()


def test_shuffle_file_preserves_records(tmp_path):
    p = tmp_path / "f.jsonl"
    records = [{"i": i} for i in range(50)]
    for r in records:
        append_record(str(p), r)

    shuffle_file(str(p), seed=42)

    after = [json.loads(line) for line in p.read_text().splitlines()]
    assert sorted(r["i"] for r in after) == list(range(50))


def test_shuffle_file_is_deterministic_with_seed(tmp_path):
    p1 = tmp_path / "a.jsonl"
    p2 = tmp_path / "b.jsonl"
    for r in [{"i": i} for i in range(20)]:
        append_record(str(p1), r)
        append_record(str(p2), r)

    shuffle_file(str(p1), seed=123)
    shuffle_file(str(p2), seed=123)

    assert p1.read_text() == p2.read_text()


def test_shuffle_file_changes_order(tmp_path):
    p = tmp_path / "f.jsonl"
    original_lines = []
    for i in range(50):
        rec = {"i": i}
        append_record(str(p), rec)
        original_lines.append(json.dumps(rec))

    shuffle_file(str(p), seed=42)
    new_lines = p.read_text().splitlines()
    assert new_lines != original_lines  # extremely unlikely to match


def test_shuffle_file_handles_empty(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    shuffle_file(str(p), seed=1)
    assert p.read_text() == ""
