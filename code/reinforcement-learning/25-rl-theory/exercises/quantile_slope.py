"""Exercise 4: the slope of the 95th percentile and of the worst seed against N."""
import numpy as np
from _load import load

ns = load("s03_slope.py")
P, R = ns["random_mdp"]()
rng = np.random.default_rng(1)
Ns = np.array([10, 30, 100, 300, 1_000, 3_000, 10_000])
errors = [ns["plugin_errors"](P, R, 0.9, N, seeds=400, rng=rng) for N in Ns]
for name, f in (("mean", np.mean), ("95th percentile", lambda e: np.quantile(e, 0.95)), ("worst of 400", np.max)):
    print(f"{name}: slope {ns['slope'](Ns, np.array([f(e) for e in errors])):.3f}")
