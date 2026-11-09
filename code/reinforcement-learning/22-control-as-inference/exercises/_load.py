"""A step's definitions, with edits: its text above its last block, executed."""
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=()):
    text = (STEPS / step).read_text(encoding="utf8").rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step)}
    exec(text, names)
    return names
