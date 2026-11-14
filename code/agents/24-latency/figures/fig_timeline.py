"""The turn of s01 at the median latencies, its tools in sequence (top) and each started when
its inputs are ready (below), as segments for a timeline: model.csv, tool.csv, glue.csv, and
labels.csv for the row names."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from desk import MEDIAN, parallel, sequential  # noqa: E402
from turn import turn  # noqa: E402

OUT = HERE.parents[2] / "figdata/agents" / HERE.name
ROWS = ["plan", *MEDIAN, "answer"]  # one row per span; the glue beside its model call

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    segs = {"model": [], "tool": [], "glue": []}
    labels = []
    for offset, schedule in ((0, sequential), (len(ROWS) + 1, parallel)):
        for name, kind, start, end in turn(MEDIAN, schedule):
            row = name if name in ROWS else ("plan" if end <= turn(MEDIAN)[1][3] + 0.03
                                             else "answer")  # glue: beside its model call
            row = offset + ROWS.index(row)
            segs[kind] += [(round(start, 3), row), (round(end, 3), row), ("nan", "nan")]
        labels += [(offset + i, n) for i, n in enumerate(ROWS)]
    for kind, rows in segs.items():
        with open(OUT / f"{kind}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "row"])
            w.writerows(rows)
    with open(OUT / "labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("row", "name"), *labels])
