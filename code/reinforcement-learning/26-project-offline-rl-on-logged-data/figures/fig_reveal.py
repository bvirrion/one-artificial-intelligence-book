"""The reveal over five seeds: each method's true return on each log, with the range over seeds, and each Q-method's
own estimate at the start against its true discounted return. About 4 minutes."""
import numpy as np
from common import load, write_rows

ns = load("s08_reveal")
METHODS = ["cloning", "naive", "CQL 1", "CQL 5"]
summary, gap = {m: [] for m in METHODS}, {m: [] for m in METHODS[1:]}
for i, (name, (noise, seed)) in enumerate(ns["LOGS"].items()):
    log, _, starts = ns["make_log"](noise, seed)
    got = {m: [] for m in METHODS}
    for k in range(5):
        for m, policy in ns["policies"](log, k).items():
            truth = ns["true_returns"](policy)
            got[m].append(truth[:, 0].mean())
            if m != "cloning":
                own = policy(starts).max(1).values.mean().item()
                gap[m].append([name, k, own, truth[:, 1].mean()])
    for j, m in enumerate(METHODS):
        x = np.array(got[m])
        summary[m].append([i + (j - 1.5) * 0.18, name, x.mean(), x.mean() - x.min(), x.max() - x.mean()])
        print(f"{name:6s} {m:8s}: mean {x.mean():6.1f}, seeds {np.round(x, 1).tolist()}")
for m, rows in summary.items():
    write_rows(f"reveal_{m.replace(' ', '').lower()}.csv", ["x", "log", "mean", "below", "above"], rows)
for m, rows in gap.items():
    write_rows(f"gap_{m.replace(' ', '').lower()}.csv", ["log", "seed", "own", "truth"], rows)
