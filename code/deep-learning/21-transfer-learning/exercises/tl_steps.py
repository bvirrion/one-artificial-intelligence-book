"""The chapter's fine-tuning step without its run: setup() gives pretrained, train, moved, x, y, test_x, test_y."""
from pathlib import Path

STEPS = Path(__file__).resolve().parent.parent / "steps"


def load(step, until):
    """Run the step's code up to the marker, and return its namespace."""
    path = STEPS / f"{step}.py"
    source = path.read_text(encoding="utf8")
    namespace = {"__name__": "exercise", "__file__": str(path)}
    exec(compile(source[:source.index(until)], step, "exec"), namespace)  # noqa: S102
    return namespace


def setup():
    """s07's namespace: the source weights loaded, 1,000 labelled target images on the canvas."""
    return load("s07_fine_tune", "\ntorch.manual_seed(0)\nmodel = pretrained()")
