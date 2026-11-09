"""A stationary point that is not a minimum: the exact gradient stays, the noisy one leaves."""
import numpy as np

rng = np.random.default_rng(11)
half = rng.normal(size=500)
c = np.ravel(np.column_stack([half, -half]))  # pairs +c, -c: the mean is exactly 0


def gradient(w, i):
    """Of the mean of the per-example losses (w^2 - 1)^2 + c_i w, over the examples i."""
    return 4 * w ** 3 - 4 * w + c[i].mean()


w = 0.0
for _ in range(10_000):
    w = w - 0.01 * gradient(w, np.arange(len(c)))
print(f"mean of c: {c.mean()}; full gradient from w = 0, 10,000 steps: w = {w}")
escapes = []
for seed in range(100):
    run, w, t = np.random.default_rng(seed), 0.0, 0
    while abs(w) < 0.5:
        w, t = w - 0.01 * gradient(w, run.integers(len(c), size=1)), t + 1
    escapes.append(t)
print(f"SGD, B = 1, rate 0.01: steps to |w| > 0.5 over 100 runs: median {np.median(escapes):.0f}, "
      f"longest {max(escapes)}")
