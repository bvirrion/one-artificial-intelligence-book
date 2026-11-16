"""Another surrogate: a random forest of 50 trees, whose spread across trees stands in for
the uncertainty. The same loop, the same 100 starts, against the Gaussian process."""
import numpy as np
import simlab

lab = simlab.Lab()
for surrogate in ("gp", "forest"):
    hours = [simlab.hours_to_hit(lab, simlab.closed_loop(
        lab, 1000, np.random.default_rng(seed), surrogate, stop_at_hit=True)[0])
        for seed in range(100)]
    q1, median, q3 = np.percentile(hours, [25, 50, 75])
    print(f"{surrogate:6s}: median {median:.0f} hours (quartiles {q1:.0f} to {q3:.0f}), "
          f"mean {np.mean(hours):.1f}")
