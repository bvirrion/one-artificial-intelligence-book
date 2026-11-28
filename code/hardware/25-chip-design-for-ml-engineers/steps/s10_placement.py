"""Sixteen macros on an 8 x 8 grid joined by 48 nets: the wirelength of 100 random
placements, of a greedy placer, and of simulated annealing. Counted; seeded."""
import random
import statistics

from placement import anneal, greedy, hpwl, netlist, random_place

nets = netlist(macros=16, nets=48, seed=0)
rng = random.Random(0)
randoms = [hpwl(nets, random_place(16, 8, rng)) for _ in range(100)]
base = statistics.mean(randoms)
print(f"random, mean of 100    HPWL {base:6.1f}  (best of the 100: {min(randoms)})")
placed = {"greedy": greedy(nets, 16, 8), "simulated annealing": anneal(nets, 16, 8)}
w = {name: hpwl(nets, where) for name, where in placed.items()}
for name in placed:
    print(f"{name:22} HPWL {w[name]:6}  {1 - w[name] / base:6.1%} shorter than random")
print(f"greedy against annealing: {w['greedy'] / w['simulated annealing'] - 1:+.1%} wirelength")
