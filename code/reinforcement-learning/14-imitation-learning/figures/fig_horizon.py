"""Share of drives off the road within T steps, for cloned drivers and for DAgger after one iteration; and the exact
cost against T in the two-state model of s07."""
import numpy as np
from common import cached, load, write_rows

GRID = list(range(50, 2001, 50))


def compute():
    ns, nd = load("s06_horizon"), load("s08_dagger")
    states, actions = ns["record"](ns["expert"], range(40))
    exits = {"clone": [], "dagger": []}
    for seed in range(5):
        learners = {"clone": ns["Clone"](states, actions, seed=seed)}
        learners["dagger"] = next(nd["dagger"](states, actions, iterations=1, seed=seed))[2]
        for name, policy in learners.items():
            exits[name] += [ns["first_exit"](policy, road, 2000) for road in range(100, 120)]
    return exits


exits = cached("horizon", "s08_dagger", compute)

def share(name, t):
    return float(np.mean([e is not None and e <= t for e in exits[name]]))


write_rows("horizon.csv", ["T", "clone", "dagger"], [[t, share("clone", t), share("dagger", t)] for t in GRID])
nq = load("s07_quadratic")
eps = nq["EPS"]
costs = [[t, nq["exact_cost"](1.0, t), nq["exact_cost"](eps, t), eps * t * t, eps * t]
         for t in (5, 10, 20, 50, 100, 200, 500, 1000)]
write_rows("quadratic.csv", ["T", "clone", "dagger", "epsT2", "epsT"], costs)
