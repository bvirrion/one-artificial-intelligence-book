import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402

x = np.linspace(-12, 12, 6_001)
dx = x[1] - x[0]


def reverse_fit(d):
    p = 0.5 * norm.pdf(x, -d / 2, 1) + 0.5 * norm.pdf(x, d / 2, 1)

    def objective(theta):
        q = norm.pdf(x, theta[0], np.exp(theta[1]))
        keep = q > 1e-300
        return np.sum(q[keep] * np.log(q[keep] / np.maximum(p[keep], 1e-300))) * dx
    best = min((minimize(objective, [m, np.log(s)], method="Nelder-Mead") for m in (0.0, d / 2)
                for s in (1.0, 1 + d / 2)), key=lambda r: r.fun)
    return best.x[0], np.exp(best.x[1]), best.fun


for d in (0.0, 2.0, 3.0, 4.0, 4.5, 5.0, 5.5, 6.0):
    m, s, v = reverse_fit(d)
    print(f"peaks {d:3.1f} apart: mean {abs(m):.3f}   sd {s:.3f}   KL(q || p) {v:.4f}   "
          f"forward sd {np.sqrt(1 + d ** 2 / 4):.3f}")
