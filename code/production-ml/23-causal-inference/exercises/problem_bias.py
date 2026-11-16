"""The problem: each estimator's mean error over 20 worlds, by the strength of selection
and the acceleration of the opted-in markets, with the growth comparison's error
predicted from the trends."""
import numpy as np
from kit import ESTIMATORS, START, load, prepare

weeks = np.arange(52)
gap_t = (weeks[weeks >= START].mean() - weeks[weeks < START].mean()) / 52
ramp = np.clip(weeks - (START - 12), 0, None) / 52
ramp_gap = ramp[weeks >= START].mean() - ramp[weeks < START].mean()
print(f"time between the periods' centres {gap_t:.3f} years; ramp gap {ramp_gap:.3f}")
print("selection accel     growth  adjusted  weighted  own trends   predicted growth")
for selection in (0.0, 1.0, 2.0):
    for accel in (0.0, 0.15, 0.3):
        err, pred = {k: [] for k in ESTIMATORS}, []
        for seed in range(20):
            m = prepare(load(seed=seed, selection=selection, accelerate=accel))
            for name, f in ESTIMATORS.items():
                err[name].append(f(m) - 0.08)
            g = m.groupby("treated").past_growth.mean()
            pred.append((g[1] - g[0]) * gap_t + accel * ramp_gap)
        row = "".join(f"{np.mean(err[k]):+10.4f}" for k in ESTIMATORS)
        print(f"  {selection:3.1f}   {accel:4.2f} {row}   {np.mean(pred):+10.4f}")
