"""Exercise 6: the bootstrap without the two runs with fewer tokens than parameters."""
import numpy as np
from lab.scaling import bootstrap_law, fit_best, pool

TARGET = (934_656, 2**22)
for label, rows in (("all 17", pool()), ("without D < P", [r for r in pool() if r["tokens_seen"] > r["parameters"]])):
    law, s = fit_best(rows), bootstrap_law(rows, n=1000, seed=0)
    cells = ", ".join(f"{k} {lo:.3f}-{hi:.3f}" for k in ("E", "a", "b")
                      for lo, hi in [np.percentile(s.param(k), [5, 95])])
    lo, hi = s.interval(*TARGET)
    print(f"{label:14s} {len(rows)} runs, rmse {law.rmse:.4f}; 90 %: {cells}; target {law.predict(*TARGET):.3f} "
          f"({lo:.3f}-{hi:.3f})")
