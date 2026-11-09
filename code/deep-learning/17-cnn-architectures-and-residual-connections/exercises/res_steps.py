"""A step of this chapter without its report: load("s07_residual")["net"](3)."""
from pathlib import Path

STEPS = Path(__file__).resolve().parent.parent / "steps"


def load(step, until="\nfor n in (1, 3, 7):"):
    """Run the step's code up to the marker, and return its namespace."""
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    namespace = {"__name__": "exercise"}
    exec(compile(source[:source.index(until)], step, "exec"), namespace)  # noqa: S102
    return namespace
