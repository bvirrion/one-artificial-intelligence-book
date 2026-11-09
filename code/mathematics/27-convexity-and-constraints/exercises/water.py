import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from scipy.optimize import brentq, minimize  # noqa: E402

noise = np.array([0.5, 1.0, 2.0, 4.0])


def powers(budget):
    level = brentq(lambda w: np.maximum(w - noise, 0).sum() - budget, noise.min(), noise.max() + budget)
    return level, np.maximum(level - noise, 0)


def rate(p):
    return np.log(1 + p / noise).sum()


level, p = powers(3.0)
print(f"P = 3: level {level:.4f}, powers {np.round(p, 4)}, total rate {rate(p):.4f}; "
      f"equal split {rate(np.full(4, 0.75)):.4f}")
lam = 1 / level
nu = np.where(p > 0, 0.0, lam - 1 / (noise + p))
print(f"lambda = 1/level = {lam:.4f}; multipliers for p_i >= 0: {np.round(nu, 4)}; mu_i p_i = {np.round(nu * p, 6)}")
result = minimize(lambda q: -rate(q), np.full(4, 0.75), bounds=[(0, None)] * 4, options={"ftol": 1e-14},
                  constraints={"type": "eq", "fun": lambda q: q.sum() - 3})
print(f"scipy: powers {np.round(result.x, 4)}, total rate {-result.fun:.4f}")
print(f"P from 3 to 3.01: rate changes by {rate(powers(3.01)[1]) - rate(p):.6f}; lambda * 0.01 = {lam * 0.01:.6f}")
for budget in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 10.0):
    print(f"P = {budget:>5}: level {powers(budget)[0]:.4f}, powers {np.round(powers(budget)[1], 4)}")
mus = np.linspace(0.01, 2, 2_000)


def dual(m):
    q = np.maximum(1 / m - noise, 0)
    return -np.log(1 + q / noise).sum() + m * (q.sum() - 3)


best = max(mus, key=dual)
print(f"dual: largest {dual(best):.4f} at lambda = {best:.3f}; primal minimum of -rate {-rate(p):.4f}")
