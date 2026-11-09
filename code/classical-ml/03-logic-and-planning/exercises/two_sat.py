"""Exercise 7: the same solver on random 2-SAT, where its decisions stay small."""
import random

from common import step

s04 = step("s04_dpll")


def random_2sat(n, m, rng):
    clauses = []
    for _ in range(m):
        names = rng.sample(range(1, n + 1), 2)
        clauses.append([v if rng.random() < 0.5 else -v for v in names])
    return clauses


def sweep(n=100, trials=40, seed=0):
    rng = random.Random(seed)
    rows = []
    for ratio in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0):
        sat, worst = 0, 0
        for _ in range(trials):
            stats = {"decisions": 0, "forced": 0}
            sat += s04.dpll(random_2sat(n, round(ratio * n), rng), stats) is not None
            worst = max(worst, stats["decisions"])
        rows.append((ratio, sat / trials, worst))
    return rows


if __name__ == "__main__":
    print("ratio, fraction satisfiable, most decisions (n = 100):")
    for row in sweep():
        print(row)
