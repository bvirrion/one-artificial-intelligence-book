"""Figure data for chapter 15: the loss gap at every step as each difference goes, and micro's time per step.

gaps.csv runs the two trainers of four steps on seed 0 (their code up to the report, executed here); speed.csv
reads the timings that steps/s10_speed.py printed (outputs/s10_speed.txt).
"""
import csv
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
FIG = HERE.parents[2] / "figdata/deep-learning/15-project-an-image-classifier-twice"
STAGES = (("s04_both", "nothing_shared"), ("s05_same_order", "same_order"), ("s06_same_init", "same_init"),
          ("s08_float64", "float64"))


def trainers(step):
    """The step's code up to its report, run as a module -> its namespace."""
    source = (HERE / "steps" / f"{step}.py").read_text(encoding="utf8")
    namespace = {"__name__": "figure"}
    exec(compile(source[:source.index("\nscores = ")], step, "exec"), namespace)  # noqa: S102
    return namespace


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    columns = {}
    for step, name in STAGES:
        run = trainers(step)
        gap = np.abs(run["micro_run"](0)[0] - run["torch_run"](0)[0])
        columns[name] = np.maximum(gap, 1e-17)  # a log axis can't show 0: an exact match prints at 1e-17
    with (FIG / "gaps.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", *columns])
        for i in range(len(columns["float64"])):
            writer.writerow([i + 1, *(f"{columns[name][i]:.3e}" for name in columns)])
    text = (HERE / "outputs" / "s10_speed.txt").read_text(encoding="utf8")
    with (FIG / "speed.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["part", "micro", "torch"])
        for i, (part, ours, theirs) in enumerate(re.findall(r"^(\w[\w ]*?)\s+micro\s+([\d.]+) ms\s+torch\s+([\d.]+) ms",
                                                             text, re.M)):
            if part != "one step":
                writer.writerow([i, ours, theirs])


if __name__ == "__main__":
    main()
