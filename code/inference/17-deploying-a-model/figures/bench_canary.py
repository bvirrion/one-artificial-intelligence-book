"""Measured data for chapter 17's canary chart: s06's good canary and s07's broken one, each version's median
time to the first token in windows of 2 s. Not run by tools/figdata.sh: its digits depend on the machine and on
its load. About two minutes."""
import os
import runpy
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name


def medians(got, fleet, v, seconds):  # the median TTFT in ms of version v's requests, per 2-second window
    out = []
    for t in np.arange(0.0, seconds, 2.0):
        ok = [1000 * (r.first - r.arrival) for r in got
              if fleet.went[r.index][1] == v and t <= r.arrival < t + 2 and not r.refused]
        out.append(f"{np.median(ok):.2f}" if ok else "nan")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(HERE)
    s06 = runpy.run_path("steps/s06_canary.py", run_name="figure")
    s07 = runpy.run_path("steps/s07_bad_canary.py", run_name="figure")
    good = s06["run"](s06["canary"])
    with tempfile.TemporaryDirectory() as tmp:
        bad = s07["run"](partial(s07["canary"], source=s07["broken"](Path(tmp))))
    errors = sum(bool(r.refused) for r in good[0] + bad[0])
    seconds = s07["SECONDS"]
    cols = [medians(*good, "v1", seconds), medians(*good, "v2", seconds), medians(*bad, "v1", seconds),
            medians(*bad, "v2", seconds)]
    rows = ["t,good_v1,good_v2,bad_v1,bad_v2"]
    rows += [f"{t + 1:.0f}," + ",".join(c[i] for c in cols) for i, t in enumerate(np.arange(0.0, seconds, 2.0))]
    (OUT / "measured_canary.csv").write_text("\n".join(rows) + "\n")
    print(f"errors in both runs: {errors}")


if __name__ == "__main__":
    main()
