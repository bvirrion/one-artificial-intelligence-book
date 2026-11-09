"""Measured data for the seconds chart: one proposal of the loop against the number of tries behind it, and one
try of the objective. Not run by tools/figdata.sh, as its digits depend on the machine and on its load."""
import csv
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name

from s01_objective import cv_auc, settings  # noqa: E402
from s05_loop import propose  # noqa: E402
from s09_noise_floor import Surrogate  # noqa: E402
from s13_seconds import bowl  # noqa: E402


def best_of(f, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return min(times)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    u = rng.random(4)
    objective = best_of(lambda: cv_auc(settings(u)))
    with (OUT / "measured_seconds.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["n", "proposal", "objective"])
        for n in (10, 20, 40, 70, 100, 150, 200, 300, 400):
            U = rng.random((n, 4))
            v = bowl(U)
            seconds = best_of(lambda U=U, v=v: propose(Surrogate(U, v), U, v, rng))
            out.writerow([n, f"{seconds:.5f}", f"{objective:.5f}"])
    (OUT / "measured_seconds.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; one core by sched_setaffinity; best of 5\n",
        encoding="utf8")


if __name__ == "__main__":
    main()
