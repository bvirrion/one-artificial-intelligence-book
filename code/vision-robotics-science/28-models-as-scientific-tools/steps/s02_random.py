"""Random search: measure candidates in a random order until a hit, 100 times over."""
import numpy as np
import simlab

lab = simlab.Lab()
hours = [simlab.hours_to_hit(lab, simlab.random_search(lab, 1000, np.random.default_rng(s)))
         for s in range(100)]
q1, median, q3 = np.percentile(hours, [25, 50, 75])
print("random search, 100 runs: hours to the first hit")
print(f"  median {median:.0f} (quartiles {q1:.0f} to {q3:.0f}), mean {np.mean(hours):.1f}, "
      f"worst {max(hours)}")
