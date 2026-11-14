"""Exercise 7: choose among each search's top ten by the mean of seeds 1-5 instead of seed 0,
and score both choices on test images with seeds 6-10, which neither choice saw."""
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from search import final, pool, run  # noqa: E402

for name, method in (("baseline", False), ("method", True)):
    top = sorted(pool(method), key=final, reverse=True)[:10]
    again = max(top, key=lambda c: mean(final(c, s) for s in range(1, 6)))
    for label, c in (("seed 0's choice", top[0]), ("seeds 1-5's choice", again)):
        val = mean(final(c, s) for s in range(1, 6))
        test = mean(run(c, s)["test"] for s in range(6, 11))
        print(f"{name:<9}{label:<19} rank {top.index(c) + 1:>2}; validation, seed 0 "
              f"{100 * final(c):.2f}, seeds 1-5 {100 * val:.2f}; test, seeds 6-10 "
              f"{100 * test:.2f}")
