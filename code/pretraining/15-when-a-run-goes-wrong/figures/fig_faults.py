"""Chart data: the training and held-out losses of the healthy run (s01) and of the eight broken ones (s02-s10), every
100 updates, as each step's summary printed them.

It reads the captured outputs, so it reruns no training, and writes through lab.runlog.write_csv.
"""
from pathlib import Path

from lab.runlog import write_csv

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name
RUNS = {"healthy": "s01_harness", "poison": "s02_poison", "shard": "s03_shard", "typo": "s04_lr",
        "guarded": "s06_guard", "uncapped": "s07_diverge", "zero_lr": "s08_zero_lr", "one_batch": "s09_one_batch",
        "frozen": "s10_frozen"}


def series(step, prefix):
    """The numbers after prefix, on the output line that starts with it."""
    rows = (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()
    line = next(row for row in rows if row.startswith(prefix))
    return [float(v) for v in line[len(prefix):].split()]


if __name__ == "__main__":
    columns = {"mid": list(range(50, 1000, 100)), "update": list(range(100, 1001, 100))}  # medians drawn mid-span
    for name, step in RUNS.items():
        columns[name] = series(step, f"{name}: loss")
        columns[f"{name}_val"] = series(step, f"{name}: held-out")
    write_csv(OUT / "faults.csv", **columns)
