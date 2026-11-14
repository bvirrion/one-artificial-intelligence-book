"""Exercise 3: a pool of 1 to 5 workers. Each tool, in the plan's order, waits for its inputs
and for a free worker; the seconds until the last returns, at the median latencies."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import MEDIAN, NEEDS  # noqa: E402

for workers in range(1, 6):
    free, end = [0.0] * workers, {}
    for n in MEDIAN:
        w = min(range(workers), key=free.__getitem__)  # the worker free first
        start = max([free[w]] + [end[d] for d in NEEDS[n]])
        end[n] = free[w] = start + MEDIAN[n]
    print(f"{workers} workers: {max(end.values()):.2f} s")
