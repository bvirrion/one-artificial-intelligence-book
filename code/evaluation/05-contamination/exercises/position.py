"""Exercise 4: the leaked items by their place in the logged transcript files (first to
fourth conversation of a file), for the clean and the leaked model."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from lab.harness import run  # noqa: E402
from leak import tuned  # noqa: E402

bench = benchmark(seed=5)
leaked = bench.replace(items=bench.items[:40], name="leaked 40")
for variant in ("clean", "leak"):
    passed = np.array(list(run(leaked, tuned(variant)).per_item("passed").values()))
    by_place = "  ".join(f"{k + 1}: {passed[k::4].mean():.1f}" for k in range(4))
    print(f"{variant:<6} pass rate by place in the file  {by_place}")
