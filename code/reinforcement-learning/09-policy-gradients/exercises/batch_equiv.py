"""Exercise 5: the batch the whole return needs to match each estimator's variance at 8 episodes."""
import numpy as np

ratios = {"reward-to-go": [0.25, 0.15, 0.22, 0.17, 0.33], "minus a constant": [0.14, 0.10, 0.10, 0.12, 0.17],
          "minus b(s)": [0.10, 0.07, 0.09, 0.06, 0.10]}  # s07's printed rows
for name, xs in ratios.items():
    xs = np.array(xs)
    print(f"{name:17s} median {8 / np.median(xs):6.1f} episodes, range {8 / xs.max():5.1f} to {8 / xs.min():6.1f}")
