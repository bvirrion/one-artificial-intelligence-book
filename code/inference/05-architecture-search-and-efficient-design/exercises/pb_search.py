"""The weekend problem: the grid's full table from the cache, the quarter-budget winner, the twin gaps, and the
probabilities of random search."""
from math import comb

from lab.nas import space, trained

cfgs = space()
full, short = trained(cfgs, budget=1.0), trained(cfgs, budget=0.25)
order = sorted(range(42), key=lambda i: full[i]["loss"])
print("top five at the full budget:")
for i in order[:5]:
    c = cfgs[i]
    print(f"  d {c.d}, heads {c.heads}, layers {c.layers}, ff {c.ff_mult}: {full[i]['loss']:.4f}")
q = min(range(42), key=lambda i: short[i]["loss"])
print(f"quarter-budget winner: d {cfgs[q].d}, heads {cfgs[q].heads}, layers {cfgs[q].layers}, ff {cfgs[q].ff_mult}; "
      f"full-budget rank {order.index(q) + 1}")
twins = {}
for i, c in enumerate(cfgs):
    twins.setdefault((c.d, c.layers, c.ff_mult), []).append(full[i]["loss"])
gaps = sorted(abs(a - b) for a, b in twins.values())
print(f"2 heads against 4, same shape: gaps from {gaps[0]:.4f} to {gaps[-1]:.4f}, median {gaps[len(gaps) // 2]:.4f}")
for k in (1, 3):
    print(f"P(10 random picks include one of the top {k}) = {1 - comb(42 - k, 10) / comb(42, 10):.4f}")
n = next(n for n in range(1, 43) if 1 - comb(41, n) / comb(42, n) >= 0.9)
print(f"random picks needed for a 90% chance of the best: {n}")
