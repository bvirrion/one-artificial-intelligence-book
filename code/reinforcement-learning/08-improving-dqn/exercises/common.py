"""Load a chapter step's functions, without running its printing part."""
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def functions(step, stop):
    names = {}
    exec((STEPS / step).read_text(encoding="utf8").split(stop)[0], names)
    return names
