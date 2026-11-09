"""Exercises load a step's definitions without its printed part; edits replace one exact line of its text."""
from pathlib import Path


def load(step, edits=()):
    text = (Path(__file__).resolve().parents[1] / "steps" / step).read_text(encoding="utf8")
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {}
    exec(text[:text.index("\nagent = ")] if "\nagent = " in text else text[:text.index("\nenv, rng")], names)
    return names
