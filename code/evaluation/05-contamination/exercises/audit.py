"""Weekend problem: the leak's gain at three batch seeds, split by item, and the share of the
benchmark gain that the leaked items explain."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from lab.harness import run  # noqa: E402
from leak import tuned  # noqa: E402

bench = benchmark(seed=5)
for seed in (1, 2, 3):
    a, b = (np.array(list(run(bench, tuned(v, seed)).per_item("passed").values()))
            for v in ("leak", "clean"))
    d = a - b
    share = d[:40].sum() / d.sum()  # items gained on the leaked 40, over items gained in all
    print(f"seed {seed}: items gained, leaked 40 {d[:40].sum():+.0f}, other 360 "
          f"{d[40:].sum():+.0f}, all {d.sum():+.0f}   leak share {share:.2f}")
