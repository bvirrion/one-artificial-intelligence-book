"""Exercise 25.7: simulated annealing on s10's netlist with budgets from 250 to 20,000 moves,
three seeds each, against the greedy placer's 161. Counted."""
import common  # noqa: F401
from placement import anneal, greedy, hpwl, netlist

nets = netlist(16, 48, seed=0)
g = hpwl(nets, greedy(nets, 16, 8))
for steps in (250, 1000, 2000, 5000, 20000):
    runs = [hpwl(nets, anneal(nets, 16, 8, steps=steps, seed=s)) for s in range(3)]
    print(f"{steps:6} moves: annealing {runs}, greedy {g}: "
          f"annealing wins {sum(r < g for r in runs)} of 3")
