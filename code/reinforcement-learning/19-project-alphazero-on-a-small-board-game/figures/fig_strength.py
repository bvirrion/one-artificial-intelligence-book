"""Strength against simulations per move at test time, for the three reference nets: move accuracy on the strong
set, from 2 to 800 simulations."""
import numpy as np
from common import load, write_rows

ns = load("s11_budget")
ns["solve"](ns["board"]())
strong = ns["positions"](200, True, 2)
nets = [ns["trained"](seed)[0] for seed in range(3)]
rows = []
for simulations in (2, 5, 10, 25, 50, 100, 200, 400, 800):
    acc = [ns["accuracy"](ns["searcher"](net, simulations), strong) for net in nets]
    rows.append([simulations, float(np.median(acc)), min(acc), max(acc)])
    print(rows[-1], flush=True)
write_rows("testtime.csv", ["simulations", "strong", "strong_lo", "strong_hi"], rows)
