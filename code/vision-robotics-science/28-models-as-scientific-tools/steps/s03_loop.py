"""The closed loop: a Gaussian process on the descriptors, fitted to everything measured so
far, and the next experiment chosen by expected improvement. Ten random hours to start."""
import numpy as np
import simlab

lab = simlab.Lab()
hours = [simlab.hours_to_hit(lab, simlab.closed_loop(lab, 1000, np.random.default_rng(seed),
                                                     stop_at_hit=True)[0])
         for seed in range(100)]
q1, median, q3 = np.percentile(hours, [25, 50, 75])
print("closed loop, 100 runs: hours to the first hit")
print(f"  median {median:.0f} (quartiles {q1:.0f} to {q3:.0f}), mean {np.mean(hours):.1f}, "
      f"worst {max(hours)}")
