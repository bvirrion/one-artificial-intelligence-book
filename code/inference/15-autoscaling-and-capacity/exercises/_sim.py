"""The definitions of chapter 15's steps without their tables, for the exercises and the problem."""
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def load(name, end, replace=()) -> dict:
    src = (STEPS / name).read_text(encoding="utf8")
    for old, new in replace:
        assert old in src
        src = src.replace(old, new)
    ns: dict = {"__name__": "exercise"}
    exec(src[:src.index(end)], ns)
    return ns


def scalers() -> dict:
    """s09: the autoscalers, the spike and the waves (each made once, about ten seconds)."""
    return load("s09_flap.py", '\nprint("scaler')


def minutes() -> dict:
    """s13: the minute model, the seasonal forecast, past and fresh fortnights."""
    return load("s13_plan.py", "\n\noptions = ")
