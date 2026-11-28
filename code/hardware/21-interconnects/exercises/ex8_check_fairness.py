"""Checks max-min fairness on 1,000 random cases: no link over its capacity, and every flow
crossing a saturated link on which no flow has more. The same checks on an equal split, in
which each link's capacity is divided among its flows and each flow takes its smallest piece."""
import random

import common  # noqa: F401
from lab.netsim import max_min_rates


def check(rates, flows, links_of, capacity):
    load = {k: sum(rates[f] for f in flows if k in links_of[f]) for k in capacity}
    feasible = all(load[k] <= c * (1 + 1e-12) for k, c in capacity.items())
    bottlenecked = all(any(load[k] >= capacity[k] * (1 - 1e-12) and
                           rates[f] >= max(rates[g] for g in flows if k in links_of[g]) * (1 - 1e-12)
                           for k in links_of[f]) for f in flows)
    return feasible, bottlenecked


rng = random.Random(0)
tally = {"max-min": [0, 0], "equal split": [0, 0]}
for _ in range(1000):
    capacity = {f"L{i}": rng.choice([1.0, 2.0, 5.0, 10.0]) for i in range(rng.randint(1, 6))}
    flows = [f"f{i}" for i in range(rng.randint(1, 8))]
    links_of = {f: rng.sample(sorted(capacity), rng.randint(1, len(capacity))) for f in flows}
    users = {k: sum(k in links_of[f] for f in flows) for k in capacity}
    split = {f: min(capacity[k] / users[k] for k in links_of[f]) for f in flows}
    for name, rates in (("max-min", max_min_rates(flows, links_of, capacity)), ("equal split", split)):
        feasible, bottlenecked = check(rates, flows, links_of, capacity)
        tally[name][0] += feasible
        tally[name][1] += bottlenecked
for name, (feasible, bottlenecked) in tally.items():
    print(f"{name:12s} within capacity {feasible:4d} of 1000, every flow bottlenecked {bottlenecked:4d} of 1000")
