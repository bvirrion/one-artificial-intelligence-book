"""Weekend problem: k jobs of g pods on S slots, every pod placed one at a time in a random order. The chance that
the slots fill with no job complete (the half-placed gang), exactly by counting and by simulation."""
from math import comb

import numpy as np


def exact(k, g, slots):
    """P(no job has all g pods among the first `slots` of a random order of the k*g pods)."""
    if slots >= k * g:
        return 0.0
    ways = [1] + [0] * slots  # ways[s]: subsets of s pods from the jobs so far, no job complete
    for _ in range(k):
        new = [0] * (slots + 1)
        for s, w in enumerate(ways):
            for c in range(min(g - 1, slots - s) + 1):
                new[s + c] += w * comb(g, c)
        ways = new
    return ways[slots] / comb(k * g, slots)


def simulate(k, g, slots, n=100_000, seed=0):
    """The same by drawing orders; and the mean share of slots held by complete jobs."""
    rng = np.random.default_rng(seed)
    first = rng.random((n, k * g)).argsort(axis=1)[:, :slots] // g  # the job of each of the first pods placed
    counts = np.stack([(first == j).sum(axis=1) for j in range(k)], axis=1)
    return (counts.max(axis=1) < g).mean(), (g * (counts == g).sum(axis=1) / slots).mean()


def with_kubesim(seeds):
    """The deadlock of s04 in the simulator itself, over many seeds of the order."""
    from jobs import job
    from lab.kubesim import Cluster
    stuck = 0
    for seed in seeds:
        cluster = Cluster({"node1": 3, "node2": 3}, shuffle=True, seed=seed)
        cluster.apply(job("a", 4, 5))
        cluster.apply(job("b", 4, 5))
        cluster.run(lambda c: all(j["status"].get("condition") for j in c.list("Job")), limit=30)
        stuck += not any(j["status"].get("condition") for j in cluster.list("Job"))
    return stuck / len(seeds)


if __name__ == "__main__":
    print(f"2 jobs of 4 on 6 slots: exact {exact(2, 4, 6):.4f} = 16/28; kubesim over 400 seeds "
          f"{with_kubesim(range(400)):.3f}")
    print(f"{'k':>3} {'g':>3} {'slots':>5} {'load':>5} {'exact':>7} {'simulated':>9} {'useful, pod at a time':>22}"
          f" {'useful, gang':>13}")
    for k, g, slots in ((2, 4, 6), (3, 4, 8), (4, 4, 12), (5, 4, 16), (8, 4, 16), (4, 8, 16), (8, 8, 32), (16, 8, 64)):
        p, useful = simulate(k, g, slots)
        print(f"{k:>3} {g:>3} {slots:>5} {k * g / slots:>5.2f} {exact(k, g, slots):>7.4f} {p:>9.4f} {useful:>22.2f} "
              f"{g * min(k, slots // g) / slots:>13.2f}")
