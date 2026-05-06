"""JSONL append-only writes, line counting, and seeded shuffle."""
import json
import os
import random
from pathlib import Path
from typing import Any


def count_lines(path: str) -> int:
    """Count non-blank lines in a JSONL file. Returns 0 if the file does not exist.

    Used for resumable generation: on startup, the script counts existing lines
    and continues from there.
    """
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def append_record(path: str, record: dict[str, Any]) -> None:
    """Append one JSON record as a single line. Creates parent dirs if needed.

    Append-mode writes mean a crash mid-batch loses at most one batch, not the
    whole run.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True) + "\n")


def shuffle_file(path: str, seed: int) -> None:
    """Shuffle the lines of a JSONL file in-place with a fixed seed.

    Loads all lines into memory; ~40MB prose file is fine. The shuffle is
    deterministic per (seed, original line order).
    """
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    if not lines:
        return
    rng = random.Random(seed)
    rng.shuffle(lines)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            if not line.endswith("\n"):
                line += "\n"
            f.write(line)
