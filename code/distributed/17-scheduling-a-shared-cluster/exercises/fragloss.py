"""Weekend problem: the fragmentation loss, the share of free slots that the next job, a whole node, cannot use."""
import random
from math import ceil
from statistics import mean

from lab.schedsim import backfill, simulate, workload

M, N = 8, 8  # nodes, slots per node


def loss(empty, k):
    """The share of the free slots outside whole free nodes, with k single-slot jobs placed."""
    return 1 - N * empty / (M * N - k)


def random_empty(k, trials, rng):
    """Mean number of empty nodes when each job goes to a node drawn at random among those with room."""
    total = 0
    for _ in range(trials):
        used = [0] * M
        for _ in range(k):
            used[rng.choice([i for i in range(M) if used[i] < N])] += 1
        total += used.count(0)
    return total / trials


rng = random.Random(0)
print(" k   random formula   random, 4000 trials   spread   packed")
for k in (2, 4, 8, 16, 32):
    formula = loss(M * (1 - 1 / M) ** k, k)
    print(f"{k:>2} {formula:16.3f} {loss(random_empty(k, 4000, rng), k):21.3f} {loss(max(0, M - k), k):8.3f} "
          f"{loss(M - ceil(k / N), k):8.3f}")
blocked = {"spread": [], "first": [], "best": []}
for seed in range(20):
    jobs = workload(seed=seed, n=2000, slots=M * N, load=0.9)
    for fit in blocked:
        r = simulate(jobs, M * N, backfill, node=N, fit=fit)
        blocked[fit].append(r.blocked / r.window)
print("the realistic mix, 20 seeds: share of the time in which the oldest waiting job had enough free slots in all,")
print("but not in whole nodes: " + ", ".join(f"{fit} {mean(v):.1%}" for fit, v in blocked.items()))
