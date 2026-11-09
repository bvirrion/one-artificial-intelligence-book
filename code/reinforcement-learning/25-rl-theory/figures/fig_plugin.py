"""The plug-in error against the number of samples per pair, beside the crude bound; and against the horizon."""
import numpy as np
from common import load, write_rows

ns = load("s04_horizon")
P, R = ns["random_mdp"]()
rng = np.random.default_rng(1)
Ns = np.unique(np.logspace(1, 4, 13).round().astype(int))
rows = []
for N in Ns:
    e = ns["plugin_errors"](P, R, 0.9, int(N), rng=rng)
    rows.append([int(N), e.mean(), np.quantile(e, 0.95), ns["crude_bound"](0.9, int(N), 5, 2)])
write_rows("plugin.csv", ["N", "mean", "q95", "bound"], rows)
print(f"N = 10: mean {rows[0][1]:.4f}; N = 10,000: mean {rows[-1][1]:.4f}, bound {rows[-1][3]:.3f}")
gammas = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99])
errors = np.array([ns["plugin_errors"](P, R, g, 1_000, rng=rng).mean() for g in gammas])
horizon = 1 / (1 - gammas)
write_rows("horizon.csv", ["horizon", "error", "slope15", "slope2"],
           [[h, e, errors[0] * (h / 2) ** 1.5, errors[0] * (h / 2) ** 2] for h, e in zip(horizon, errors, strict=True)])
print(f"horizon 2: {errors[0]:.4f}; horizon 100: {errors[-1]:.4f}; slope {ns['slope'](horizon, errors):.2f}")
