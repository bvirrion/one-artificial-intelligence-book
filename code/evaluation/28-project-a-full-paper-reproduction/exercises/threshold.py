"""Exercise 6: the main setting's delay read at other levels than 0.99."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grokking import first, run  # noqa: E402

logs = [run(seed=s) for s in range(5)]
for level in (0.5, 0.9, 0.99, 0.999):
    fit = [first(log, "train", level) for log in logs]
    gen = [first(log, "test", level) for log in logs]
    print(f"level {level}: training at {statistics.median(fit)}, held-out at "
          f"{statistics.median(g if g is not None else 10 ** 9 for g in gen)} (median), "
          f"each seed {gen}")
