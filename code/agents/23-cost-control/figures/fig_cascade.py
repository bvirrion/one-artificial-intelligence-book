"""Accuracy against cost for the two deferral rules over a fine grid of thresholds, and the two
models alone, on s04's traffic: margin.csv, logprob.csv and models.csv."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from cascade import answers, cascade, single  # noqa: E402
from traffic import traffic  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name

if __name__ == "__main__":
    tasks = traffic(3000, seed=1)
    small, big = answers(tasks)
    OUT.mkdir(parents=True, exist_ok=True)
    grids = {"margin": (lambda a: a["margin"], (0.999, 0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7,
                                                0.6, 0.5, 0.4, 0.3, 0.2, 0.0)),
             "logprob": (lambda a: a["logprob"], (-0.1, -0.25, -0.5, -0.75, -1, -1.5, -2, -2.5,
                                                  -3, -4, -5, -7, -10, -100))}
    for rule, (score, grid) in grids.items():
        with open(OUT / f"{rule}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["threshold", "cost", "right"])
            for th in grid:
                acc, cost, _ = cascade(tasks, small, big, score, th)
                w.writerow([th, round(cost, 2), round(acc, 4)])
    with open(OUT / "models.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "cost", "right"])
        for name, table in (("ASSISTANT-S", small), ("ASSISTANT", big)):
            acc, cost = single(tasks, table)
            w.writerow([name, round(cost, 2), round(acc, 4)])
