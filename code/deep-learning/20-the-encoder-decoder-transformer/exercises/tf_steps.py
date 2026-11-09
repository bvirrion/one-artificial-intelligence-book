"""A step of this chapter without its report: load("s14_sweep", "\nfor d, N in")["run"]."""
from pathlib import Path

STEPS = Path(__file__).resolve().parent.parent / "steps"


def load(step, until):
    """Run the step's code up to the marker, and return its namespace."""
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    namespace = {"__name__": "exercise"}
    exec(compile(source[:source.index(until)], step, "exec"), namespace)  # noqa: S102
    return namespace


def sweep():
    """The namespace of the sweep step: Transformer, paper_rate, evaluate, run, train, test."""
    return load("s14_sweep", "\nfor d, N in")


def trained(names, d=32, N=2, steps=600):
    """Run the sweep's training once and keep the model: run() returns only its evaluation."""
    kept = {}
    evaluate = names["evaluate"]

    def keep(model, source, target):
        kept["model"] = model
        return evaluate(model, source, target)

    names["evaluate"] = keep
    result = names["run"](d, N, steps)
    names["evaluate"] = evaluate
    return kept["model"], result
