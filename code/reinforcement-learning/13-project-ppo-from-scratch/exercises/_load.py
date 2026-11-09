"""A step's definitions, with edits: its text above the acceptance run's marker, or above its last block."""
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(step, edits=(), extra=None):
    text = (STEPS / step).read_text(encoding="utf8")
    text = text.split("\n# The acceptance run")[0] if "\n# The acceptance run" in text else text.rsplit("\n\n\n", 1)[0]
    for old, new in edits:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    names = {"__file__": str(STEPS / step), **(extra or {})}
    exec(text, names)
    return names
