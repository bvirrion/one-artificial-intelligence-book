"""Shared by the exercises: a copy of lab/engine's worker.cpp and router.rs, with some text replaced."""
from pathlib import Path

from lab.engine_ctl import ENGINE


def edited(where, edits=()) -> Path:
    """Write worker.cpp and router.rs into the directory where, each (file, old, new) applied once."""
    where = Path(where)
    where.mkdir(parents=True, exist_ok=True)
    for name in ("worker.cpp", "router.rs"):
        text = (ENGINE / name).read_text(encoding="utf8")
        for file, old, new in edits:
            if file == name:
                assert old in text, old
                text = text.replace(old, new)
        (where / name).write_text(text, encoding="utf8")
    return where
