import numpy as np
from lab.scaling import GRIDS, budget_of, run_behaviour

runs = sorted((run_behaviour(p) for p in GRIDS["behaviour"]), key=lambda r: r["held_out"], reverse=True)
print(f"{'run':>4s}{'tokens':>12s}{'C = 6PD':>10s}{'held-out':>10s}{'next word':>11s}{'(se)':>7s}{'repeats':>9s}")
for r in runs:
    b = r["behaviour"]
    se = np.sqrt(b["next word"] * (1 - b["next word"]) / 400)
    print(f"{r['name']:>4s}{r['tokens_seen']:12,}{budget_of(r):10.3g}{r['held_out']:10.4f}"
          f"{b['next word']:11.3f}{se:7.3f}{b['repeats']:9.3f}")
loss = np.array([r["held_out"] for r in runs])
for k in ("next word", "repeats"):
    y = np.array([r["behaviour"][k] for r in runs])
    slope = np.polyfit(loss, y, 1)[0]
    print(f"{k}: {slope:+.3f} a nat of held-out loss, correlation {np.corrcoef(loss, y)[0, 1]:+.2f}")
