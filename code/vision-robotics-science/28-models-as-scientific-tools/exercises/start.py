"""Exercise: how many random hours should the loop start with? 2, 10 and 40, 100 runs each."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import simlab  # noqa: E402

lab = simlab.Lab()
for start in (2, 10, 40):
    hours = [simlab.hours_to_hit(lab, simlab.closed_loop(
        lab, 1000, np.random.default_rng(s), start=start, stop_at_hit=True)[0])
        for s in range(100)]
    q1, med, q3 = np.percentile(hours, [25, 50, 75])
    print(f"start {start:2d}: median {med:.0f} (quartiles {q1:.0f} to {q3:.0f}), "
          f"mean {np.mean(hours):.1f}")
