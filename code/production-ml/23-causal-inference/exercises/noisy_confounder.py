"""Exercise 6: adjustment when past growth is measured with more noise, 20 worlds."""
import numpy as np
from kit import adjusted, load, naive_change, prepare

rng = np.random.default_rng(6)
worlds = [prepare(load(seed=s)) for s in range(20)]
for extra in (0.0, 0.02, 0.05, 0.10):  # added to the 0.02 the panel already has
    errors = []
    for m in worlds:
        m = m.assign(past_growth=m.past_growth + rng.normal(0, extra, len(m)))
        errors.append(adjusted(m) - 0.08)
    print(f"extra noise {extra:.2f}: adjusted mean error {np.mean(errors):+.4f}")
print(f"growth comparison mean error {np.mean([naive_change(m) - 0.08 for m in worlds]):+.4f}")
