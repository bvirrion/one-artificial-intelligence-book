"""Exercise 5: a prior over faults. How much more common must the optimiser fault be than each other run of the
table before the best order runs the overfit probe earlier?"""
from itertools import permutations

from lab.fault_bench import PROBES, signatures, triage
from lab.sft import cached

table = cached("lab.fault_bench:probe_table", seed=1)
sigs = signatures(table)
seconds = {p: sum(r["probes"][p]["seconds"] for r in table.values()) / len(table) for p in PROBES}


def cost(order, weights):
    spent = {n: sum(seconds[p] for p in triage(sigs[n], order, sigs)["used"]) for n in sigs}
    return sum(weights[n] * spent[n] for n in sigs) / sum(weights.values())


for w in (1, 3, 10, 30, 100):
    weights = {n: (w if n == "O1" else 1.0) for n in sigs}
    best = min(permutations(PROBES), key=lambda o: cost(o, weights))
    print(f"O1 x{w:<4} overfit in place {best.index('overfit') + 1}, {cost(best, weights):5.2f} s: {' > '.join(best)}")
