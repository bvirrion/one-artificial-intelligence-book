"""Run a step of this chapter as a script, with some of its lines changed, and hand back its variables."""
from pathlib import Path

STEPS = Path(__file__).resolve().parents[1] / "steps"


def run(step, replace=(), stop=None):
    src = (STEPS / step).read_text(encoding="utf8")
    for old, new in replace:
        assert old in src, old
        src = src.replace(old, new)
    if stop:
        src = src.split(stop)[0]
    ns = {"__name__": "__main__"}
    exec(compile(src, str(STEPS / step), "exec"), ns)  # noqa: S102
    return ns
