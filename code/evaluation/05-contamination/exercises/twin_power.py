"""Exercise 8: the twin gap of the leaked model on the 40 leaked items, with 1, 2, 5 and
10 twins per item: the estimate and the width of its interval."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark, twin  # noqa: E402
from lab.evalstats import paired_diff  # noqa: E402
from lab.harness import run  # noqa: E402
from leak import tuned  # noqa: E402

bench, model = benchmark(seed=5), tuned("leak")
items = bench.items[:40]


def passed(its, name):
    return np.array(list(run(bench.replace(items=tuple(its), name=name), model)
                         .per_item("passed").values()))


own = passed(items, "leaked 40")
twins = [passed([twin(it, s) for it in items], f"leaked 40 twins {s}") for s in range(10)]
for k in (1, 2, 5, 10):
    gap = paired_diff(own, np.mean(twins[:k], axis=0)).interval
    print(f"{k:>2} twins per item: gap {gap}  width {gap.width:.3f}")
