"""Exercise: a surrogate that knows nothing. The Gaussian process reads 14 random numbers per
candidate in place of its descriptors, new ones for each run. Hours to a hit over 100 runs."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import simlab  # noqa: E402

lab = simlab.Lab()
hours = []
for s in range(100):                           # new random numbers for each run
    lab.x = np.random.default_rng(1000 + s).normal(size=lab.x.shape)
    order = simlab.closed_loop(lab, 1000, np.random.default_rng(s), stop_at_hit=True)[0]
    hours.append(simlab.hours_to_hit(lab, order))
q1, med, q3 = np.percentile(hours, [25, 50, 75])
print(f"blind surrogate: median {med:.0f} (quartiles {q1:.0f} to {q3:.0f}), "
      f"mean {np.mean(hours):.1f}")
