"""Exercise 4: three seeds of the 8- and 44-layer networks, plain and residual: the spread behind s03 and s07."""
import statistics

import torch
from res_steps import load

names = load("s07_residual")
for plain in (True, False):
    for n in (1, 7):
        finals = []
        for seed in range(3):
            torch.manual_seed(seed)
            model = names["net"](n, plain=plain)
            names["train"](model, seed=seed)
            finals.append(names["scores"](model)[0])
        print(f"{'plain' if plain else 'residual':8s} {6 * n + 2:2d} layers  training loss "
              + " ".join(f"{v:.3f}" for v in finals)
              + f"   mean {statistics.mean(finals):.3f} +- {statistics.stdev(finals):.3f}")
