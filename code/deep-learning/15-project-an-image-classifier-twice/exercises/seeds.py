"""Ten seeds of each framework as in steps/s04_both.py: is a gap of a few tenths of a point visible?"""
import numpy as np
from twin_steps import load

run = load("s04_both")
scores = np.array([[run["micro_run"](s)[1], run["torch_run"](s)[1]] for s in range(10)])
for name, column in (("micro", 0), ("torch", 1)):
    values = scores[:, column]
    print(f"{name}  mean {values.mean():.4f}   spread {values.std(ddof=1):.4f}   "
          f"standard error {values.std(ddof=1) / np.sqrt(len(values)):.4f}")
gap = scores[:, 0].mean() - scores[:, 1].mean()
error = np.sqrt((scores.std(axis=0, ddof=1) ** 2 / len(scores)).sum())
print(f"gap {gap:+.4f}   its standard error {error:.4f}   ratio {gap / error:+.2f}")
