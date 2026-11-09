"""The reference run of s06 for three seeds, through the cache: raw move accuracy on both sets at every iteration,
and every fifth iteration the net with search, its accuracy on strong play and its record against the solver."""
import numpy as np
from common import load, write_rows

ns = load("s06_loop")
logs = [ns["trained"](seed)[1] for seed in range(3)]
rows = []
for i in range(len(logs[0])):
    it = logs[0][i][0]
    raw_random = [log[i][3] for log in logs]
    raw_strong = [log[i][4] for log in logs]
    rows.append([it, float(np.median(raw_random)), min(raw_random), max(raw_random), float(np.median(raw_strong)),
                 min(raw_strong), max(raw_strong)])
write_rows("accuracy.csv", ["iteration", "random", "random_lo", "random_hi", "strong", "strong_lo", "strong_hi"], rows)
rows = []
for seed, log in enumerate(logs):
    for r in log:
        if len(r) > 5:
            rows.append([seed, r[0], r[5], r[6], r[7], r[8]])
            print(seed, r)
write_rows("searched.csv", ["seed", "iteration", "strong", "won", "drawn", "lost"], rows)
rows = [[r[0], *(log[i][8] for log in logs), *(log[i][5] for log in logs)] for i, r in enumerate(logs[0]) if len(r) > 5]
write_rows("record.csv", ["iteration", "lost0", "lost1", "lost2", "strong0", "strong1", "strong2"], rows)
