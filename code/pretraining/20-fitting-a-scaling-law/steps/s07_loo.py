import numpy as np
from lab.scaling import fit_best, pool

rows = pool()
TARGET = (934_656, 2**22)
law = fit_best(rows)
print(f"{'left out':9s}{'tokens':>12s}{'loss':>8s}{'in fit':>8s}{'left out':>10s}{'E':>7s}{'b':>7s}{'target':>8s}")
errors = []
for i, r in enumerate(rows):
    other = fit_best(rows[:i] + rows[i + 1:])  # the law without this run, from 108 starts
    inside = law.predict(r["parameters"], r["tokens_seen"]) - r["held_out"]
    errors.append(other.predict(r["parameters"], r["tokens_seen"]) - r["held_out"])
    print(f"{r['name']:9s}{r['tokens_seen']:12,}{r['held_out']:8.4f}"
          f"{inside:+8.4f}{errors[-1]:+10.4f}"
          f"{other.params['E']:7.3f}{other.params['b']:7.3f}{other.predict(*TARGET):8.3f}")
print(f"in-sample rmse {law.rmse:.4f}; leave-one-run-out rmse {np.sqrt(np.mean(np.square(errors))):.4f}")
