"""Exercise: the run that best tells the floor form from Kaplan's, under a cap on its compute."""
import numpy as np
from lab.scaling import GRIDS, TIERS, GridPoint, bootstrap_law, pool, run_point, size_of

rows = pool() + [run_point(p) for p in GRIDS["next"]]
samples = {f: bootstrap_law(rows, f, n=200, seed=0) for f in ("hoffmann", "kaplan")}
CAP, NOISE = 2.5e13, 0.01  # at most a little over G4 on 8,388,608 tokens; one seed's noise at this size
out = []
for t in TIERS:
    for n in (2**21, 2**22, 2**23, 2**24):
        P = size_of(GridPoint.tier(t, n))
        if 6 * P * n > CAP:
            continue
        pred = {f: s.predict(P, n) for f, s in samples.items()}
        lo, hi = {}, {}
        for f, v in pred.items():
            lo[f], hi[f] = np.percentile(v, [5, 95])
        gap = abs(np.median(pred["hoffmann"]) - np.median(pred["kaplan"]))
        spread = (hi["hoffmann"] - lo["hoffmann"] + hi["kaplan"] - lo["kaplan"]) / 2 + NOISE
        out.append((gap / spread, t, n, 6 * P * n, np.median(pred["hoffmann"]), np.median(pred["kaplan"])))
print(f"{'run':>4s}{'tokens':>12s}{'C = 6PD':>10s}{'floor':>8s}{'Kaplan':>8s}{'gap/spread':>12s}")
for score, t, n, C, f, k in sorted(out, reverse=True)[:6]:
    print(f"{t:>4s}{n:12,}{C:10.3g}{f:8.3f}{k:8.3f}{score:12.2f}")
