"""Exercise 1: the samples per pair the crude bound asks for, against what the measured mean error needs."""
import numpy as np
from _load import load

ns = load("s03_slope.py")
gamma, S, A, delta, eps = 0.9, 5, 2, 0.05, 0.1
need = 2 * np.log(2 * S * A / delta) * gamma**2 / ((1 - gamma) ** 4 * eps**2)
print(f"crude bound at or below {eps}: N >= {need:,.0f} per pair; "
      f"check: bound there {ns['crude_bound'](gamma, need, S, A):.4f}")
P, R = ns["random_mdp"]()
rng = np.random.default_rng(1)
for N in (10, 15, 20, 30):
    print(f"N = {N}: mean error {ns['plugin_errors'](P, R, gamma, N, rng=rng).mean():.4f}")
