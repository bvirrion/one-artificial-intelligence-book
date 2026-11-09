"""Theorem 1 of Double DQN: the smallest possible overestimation, against what noise of variance C usually gives."""
import numpy as np

rng = np.random.default_rng(0)
for m in (2, 10, 100):
    draws = rng.normal(0.0, 1.0, size=(100000, m))
    draws -= draws.mean(axis=1, keepdims=True)
    draws /= np.sqrt((draws**2).mean(axis=1, keepdims=True))
    print(f"m = {m:3d}: lower bound sqrt(C/(m-1)) = {np.sqrt(1 / (m - 1)):.4f};"
          f" mean max of centred noise with C = 1: {draws.max(axis=1).mean():.4f}")
tight = np.array([1.0] * 9 + [-9.0])
tight /= np.sqrt((tight**2).mean())
print(f"nine equal errors and one large negative one, m = 10: mean {tight.mean():.4f}, max {tight.max():.4f}")
