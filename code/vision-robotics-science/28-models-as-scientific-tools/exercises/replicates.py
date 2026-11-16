"""Exercise: the replicate rule at noise 0.6, with a 60-hour budget in all. Re-measure the
top `top` candidates `times` times each, so the loop itself runs 60 - top * times hours."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import simlab  # noqa: E402

lab = simlab.Lab(noise=0.6)
for top, times in ((1, 0), (3, 1), (3, 3), (5, 3), (3, 6), (10, 3)):
    picks = []
    for seed in range(100):
        rng = np.random.default_rng(seed)
        order, seen = simlab.closed_loop(lab, 60 - top * times, rng)
        pick = simlab.replicate(lab, order, seen, rng, top, times)[0] if times else \
            order[np.argmax(seen)]
        picks.append(lab.hits[pick])
    print(f"top {top:2d}, {times} more each: loop {60 - top * times} hours, the pick is a "
          f"hit {np.mean(picks):.0%}")
