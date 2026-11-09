"""Exercise 5: the winner's curse against the number of seeds tried. From the twenty runs of listing s11, every
subset of k runs is a sweep of k seeds: how optimistic is its winner's selection number, on average?"""
import itertools
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s11_best_of import results  # noqa: E402


def curse(runs, k, draws=2000, seed=0):
    gap = statistics.mean(r - s for s, r in runs.values())
    rng, seeds = random.Random(seed), list(runs)
    subsets = itertools.combinations(seeds, k) if k in (1, 19, 20) else (rng.sample(seeds, k) for _ in range(draws))
    out = []
    for subset in subsets:
        best = min(subset, key=lambda s: runs[s][0])
        out.append(runs[best][1] - runs[best][0] - gap)
    return statistics.mean(out)


if __name__ == "__main__":
    runs = results()
    for k in (1, 2, 5, 10, 20):
        bias = round(curse(runs, k), 4) + 0.0  # + 0.0 turns a rounded -0.0 into 0.0, printed +0.0000
        print(f"best of {k:2} seeds: the winner's selection number is optimistic by {bias:+.4f}")
