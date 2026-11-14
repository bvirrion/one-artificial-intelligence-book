import math

from lab.evalstats import z_for
from s02_commitment import OURS
from trainrun import curve, run

N, Z = 200, z_for(0.90)  # 1.645: one-sided at 95 %
record = run(seed=1)
truth = dict(curve(record))
threshold = OURS.levels[-1].score
se = math.sqrt(threshold * (1 - threshold) / N)
print(f"standard error of one evaluation near the threshold: {se:.4f}; z = {Z:.3f}")
for k in (200, 100, 50, 25):
    growth = max(truth[u + k] - truth[u] for u in truth if u + k in truth)
    margin = growth + Z * se
    print(f"every {k:3} updates: growth per interval {growth:.3f}, margin {margin:.3f},"
          f" alert at {threshold - margin:.3f}, {max(truth) // k:2} evaluations")
