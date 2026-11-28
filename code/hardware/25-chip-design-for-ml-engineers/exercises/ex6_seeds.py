"""Exercise 25.6: s10 on five netlists: random mean, greedy and annealing wirelength, and
greedy against annealing. Counted; seeded."""
import random
import statistics

import common  # noqa: F401
from placement import anneal, greedy, hpwl, netlist, random_place

for seed in range(5):
    nets = netlist(16, 48, seed=seed)
    rng = random.Random(seed)
    base = statistics.mean(hpwl(nets, random_place(16, 8, rng)) for _ in range(100))
    g, a = hpwl(nets, greedy(nets, 16, 8)), hpwl(nets, anneal(nets, 16, 8, seed=seed))
    print(f"netlist {seed}: random {base:5.1f}, greedy {g} ({1 - g / base:.0%} shorter), "
          f"annealing {a} ({1 - a / base:.0%}); greedy {g / a - 1:+.1%}")
