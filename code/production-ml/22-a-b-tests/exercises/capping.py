"""Exercise 4: revenue per user capped at a percentile, against the plain metric."""
import numpy as np
from abkit import expsim, outcomes, salts
from lab.evalstats import items_for_power

both = outcomes(expsim.Effect(conversion=0.05))
plain = both[0]["revenue"]
arms = salts("aa", 1_000)
for name, q in (("no cap", None), ("99th", 99), ("99.9th", 99.9), ("99.99th", 99.99)):
    cap = np.inf if q is None else np.percentile(plain, q)
    y0, y1 = (np.minimum(b["revenue"], cap) for b in both)
    need = items_for_power(np.sqrt(2) * y0.std(ddof=1), 0.01 * y0.mean())
    aa = np.mean([expsim.difference(y0, a).p < 0.05 for a in arms])
    true = y1.mean() / y0.mean() - 1
    print(f"{name:8s} cap {cap:9.2f}: sd {y0.std(ddof=1):7.3f}, 1 % needs {need:,} an "
          f"arm, A/A p < 0.05 in {aa:.3f}, true lift {true:+.4f}")
