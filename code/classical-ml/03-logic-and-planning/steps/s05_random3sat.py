import random
import statistics

from s04_dpll import dpll


def random_3sat(n, m, rng):
    clauses = []
    for _ in range(m):
        names = rng.sample(range(1, n + 1), 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in names])
    return clauses


def sweep(n, ratios, trials=50, seed=0):
    rng = random.Random(seed)
    rows = []
    for ratio in ratios:
        sat, decisions = 0, []
        for _ in range(trials):
            stats = {"decisions": 0, "forced": 0}
            sat += dpll(random_3sat(n, round(ratio * n), rng), stats) is not None
            decisions.append(stats["decisions"])
        rows.append((ratio, sat / trials, statistics.median(decisions)))
    return rows


if __name__ == "__main__":
    print("ratio  fraction satisfiable  median decisions  (n = 40, 50 formulas each)")
    for ratio, fraction, median in sweep(40, [2, 3, 3.5, 4, 4.25, 4.5, 5, 6, 8]):
        print(f"{ratio:5.2f} {fraction:12.2f} {median:18.1f}")
