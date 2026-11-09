"""Weekend problem: a colleague's run, three candidate causes, four one-minute probes. The expected time of every
order, the best one, and two orders compared by simulation when probes err."""
import random
from itertools import permutations

PRIOR = {"labels": 0.5, "grader": 0.3, "stop id": 0.2}
ROWS = {"labels": {"round trip": 0, "gold audit": 1, "reward probe": 1, "shuffle": 0},
        "grader": {"round trip": 0, "gold audit": 1, "reward probe": 1, "shuffle": 1},
        "stop id": {"round trip": 1, "gold audit": 0, "reward probe": 0, "shuffle": 0}}
PROBES = ("round trip", "gold audit", "reward probe", "shuffle")
MINUTES = dict.fromkeys(PROBES, 1.0)


def run(flags, order):
    """Probes in order until one cause is left; returns (cause or None, minutes)."""
    left, spent = list(ROWS), 0.0
    for p in order:
        spent += MINUTES[p]
        left = [c for c in left if ROWS[c][p] == flags[p]]
        if len(left) <= 1:
            return (left[0] if left else None), spent
    return None, spent


def expected(order):
    return sum(PRIOR[c] * run(ROWS[c], order)[1] for c in ROWS)


table = sorted((expected(o), o) for o in permutations(PROBES))
print("expected minutes by order:")
for e, o in table:
    print(f"  {e:.2f}  {' > '.join(o)}")
best, worst = table[0][1], table[-1][1]


def simulate(order, n=20000, miss=0.1, false=0.05, seed=1):
    rng = random.Random(seed)
    causes, weights = list(PRIOR), list(PRIOR.values())
    right = minutes = unknown = 0
    for _ in range(n):
        c = rng.choices(causes, weights)[0]
        flags = {p: (rng.random() > miss) if ROWS[c][p] else (rng.random() < false) for p in PROBES}
        said, spent = run(flags, order)
        right += said == c
        unknown += said is None
        minutes += spent
    return right / n, unknown / n, minutes / n


for label, o in (("best", best), ("worst", worst)):
    r, u, m = simulate(o)
    print(f"{label}: {' > '.join(o)}; with errors: right {r:.3f}, no cause left {u:.3f}, {m:.2f} minutes")
