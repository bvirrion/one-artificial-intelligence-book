"""Exercise 7: delta debugging with a test that sometimes fails for no reason. One culprit among eight changes; with
probability p a run without it fails anyway. How often is the answer wrong, and does repeating each run help?"""
import random

from lab.configs import ddmin

CHANGES = [f"c{i}" for i in range(8)]


def trial(rng, p, repeats):
    runs = 0

    def fails(subset):
        nonlocal runs
        votes = 0
        for _ in range(repeats):
            runs += 1
            votes += "c5" in subset or rng.random() < p
        return votes * 2 > repeats
    return ddmin(CHANGES, fails) == ["c5"], runs


rng = random.Random(0)
for p in (0.0, 0.05, 0.1, 0.2):
    for repeats in (1, 3):
        results = [trial(rng, p, repeats) for _ in range(4000)]
        right = sum(r for r, _ in results) / len(results)
        runs = sum(n for _, n in results) / len(results)
        print(f"p = {p:.2f}, {repeats} run(s) per probe: right {right:.3f}, {runs:.1f} runs on average")
