"""Offline DQN, CQL (alpha 1) and behavioural cloning on the CartPole log, 3 seeds: the mean Q on the log and the
greedy return every 500 updates. Q is not drawn for cloning, whose outputs are logits."""
import numpy as np
import torch
from common import load, write_rows

ns = load("s08_deep_cql")
log = ns["cartpole_log"]()
rows = []
for method in ("dqn", "cql", "clone"):
    for seed in range(3):
        for updates in range(500, 5001, 500):
            if method == "clone":
                net, mean_q = ns["clone"](log, seed, updates), float("nan")
            else:
                net = ns["offline_dqn"](log, seed, updates, alpha=1.0 if method == "cql" else 0.0)[0]
                with torch.no_grad():
                    mean_q = net(log[0]).mean().item()
            rows.append([method, seed, updates, mean_q, ns["balance"](net)])
            print(rows[-1], flush=True)
med = []
for method in ("dqn", "cql", "clone"):
    for updates in range(500, 5001, 500):
        pick = [r for r in rows if r[0] == method and r[2] == updates]
        med.append([method, updates, float(np.median([r[3] for r in pick])), float(np.median([r[4] for r in pick])),
                    min(r[4] for r in pick), max(r[4] for r in pick)])
write_rows("deep_all.csv", ["method", "seed", "updates", "mean_q", "ret"], rows)
for method in ("dqn", "cql", "clone"):
    write_rows(f"deep_{method}.csv", ["updates", "mean_q", "ret", "ret_lo", "ret_hi"],
               [r[1:] for r in med if r[0] == method])
