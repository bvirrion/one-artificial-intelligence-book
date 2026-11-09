"""The two trainers of a step of this chapter, without its report: load("s08_float64")["micro_run"](0)."""
from pathlib import Path

STEPS = Path(__file__).resolve().parent.parent / "steps"


def load(step, until="\nscores = "):
    """Run the step's code up to its report, and return its namespace."""
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    namespace = {"__name__": "exercise"}
    exec(compile(source[:source.index(until)], step, "exec"), namespace)  # noqa: S102
    return namespace
