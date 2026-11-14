"""Exact data for chapter 1's chart: refused attempts in each 10 s of the job, for clients that retry at once (s07)
and clients that back off with full jitter and give up after 3 retries (s08). Same model, same requests, the same
simulated server."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def step(name):
    return runpy.run_path(str(HERE / "steps" / name), run_name="figure")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with redirect_stdout(io.StringIO()):
        s07, s08 = step("s07_retry_now.py"), step("s08_backoff.py")
        now = s07["run"](s07["wait_after"])
        back = s08["run"](s08["backoff"](3))
    bins = np.arange(0, 460, 10)
    a, _ = np.histogram(now, bins)
    b, _ = np.histogram(back, bins)
    rows = ["t,retry_now,backoff"] + [f"{t + 5},{x},{y}" for t, x, y in zip(bins[:-1], a, b, strict=True)]
    (OUT / "refusals.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
