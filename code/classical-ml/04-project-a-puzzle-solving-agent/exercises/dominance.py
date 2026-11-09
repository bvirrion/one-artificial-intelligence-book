"""Weekend problem: effective branching factor from the exact table, for three heuristics."""
import random
from collections import defaultdict

import common  # noqa: F401
from s01_agent import astar, breadth_first
from s02_eight import Sliding
from s03_table import exact_distances


def effective_branching(expanded, depth):
    """The b with 1 + b + ... + b^depth = expanded + 1, by bisection."""
    low, high = 1.0, 10.0
    for _ in range(60):
        b = (low + high) / 2
        if sum(b**i for i in range(depth + 1)) < expanded + 1:
            low = b
        else:
            high = b
    return b


def by_length(lengths=(8, 12, 16, 20, 24), count=30, seed=0):
    distance = exact_distances()
    groups = defaultdict(list)
    for state, d in sorted(distance.items()):
        groups[d].append(state)
    rng = random.Random(seed)
    rows = []
    for length in lengths:
        blind = plain = better = 0
        for state in rng.sample(groups[length], count):
            p = Sliding(3, state)
            blind += breadth_first(p)[1]["expanded"]
            plain += astar(p, p.misplaced)[1]["expanded"]
            better += astar(p, p.manhattan)[1]["expanded"]
        rows.append((length, blind / count, plain / count, better / count))
    return rows


def dominance_share():
    """Is Manhattan at least misplaced in every state, and at most the distance?"""
    distance = exact_distances()
    p = Sliding(3, (1, 2, 3, 4, 5, 6, 7, 8, 0))
    return sum(p.misplaced(s) <= p.manhattan(s) <= d for s, d in distance.items()), len(distance)


def hardest():
    """Expansions on every state at the greatest distance."""
    distance = exact_distances()
    far = max(distance.values())
    states = [s for s, d in sorted(distance.items()) if d == far]
    rows = []
    for state in states:
        p = Sliding(3, state)
        rows.append((state, astar(p, p.misplaced)[1]["expanded"], astar(p, p.manhattan)[1]["expanded"]))
    return rows


if __name__ == "__main__":
    print("the hardest states:", hardest())
    print("length  expanded: blind, misplaced, Manhattan; factors")
    for length, a, b, c in by_length():
        factors = [round(effective_branching(x, length), 2) for x in (a, b, c)]
        print(f"{length:3d} {a:10.1f} {b:9.1f} {c:8.1f}  {factors}")
    print("Manhattan between misplaced and the distance:", dominance_share())
