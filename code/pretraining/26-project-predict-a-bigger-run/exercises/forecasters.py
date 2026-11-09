"""The weekend problem: three forecasters' 90 % intervals for six invented runs, and the runs' losses."""
import numpy as np
from lab.scaling import interval_score

ACTUAL = [3.104, 2.951, 2.837, 2.742, 2.668, 2.611]
FORECASTS = {  # point, low, high for each run, written before each run began
    "A": [(3.09, 3.07, 3.11), (2.93, 2.91, 2.95), (2.80, 2.78, 2.82), (2.70, 2.68, 2.72), (2.62, 2.60, 2.64),
          (2.55, 2.53, 2.57)],
    "B": [(3.20, 2.90, 3.50), (3.05, 2.75, 3.35), (2.93, 2.63, 3.23), (2.84, 2.54, 3.14), (2.76, 2.46, 3.06),
          (2.70, 2.40, 3.00)],
    "C": [(3.11, 3.03, 3.19), (2.97, 2.89, 3.05), (2.85, 2.76, 2.94), (2.76, 2.66, 2.86), (2.68, 2.57, 2.79),
          (2.61, 2.49, 2.73)],
}
print(f"{'':3s}{'mean abs error':>15s}{'covered':>9s}{'mean width':>12s}{'interval score':>16s}")
for name, f in FORECASTS.items():
    errors = [abs(p - y) for (p, _, _), y in zip(f, ACTUAL, strict=True)]
    covered = sum(lo <= y <= hi for (_, lo, hi), y in zip(f, ACTUAL, strict=True))
    scores = [interval_score(lo, hi, y) for (_, lo, hi), y in zip(f, ACTUAL, strict=True)]
    print(f"{name:3s}{np.mean(errors):15.3f}{covered:7d}/6{np.mean([hi - lo for _, lo, hi in f]):12.3f}"
          f"{np.mean(scores):16.3f}")
