"""Weekend problem: the price of a line of einsum."""
import time
from functools import cache
from itertools import product

import numpy as np


def counted_pair(spec, sizes):
    """Multiplications of a pairwise step, counted by walking it, one value of each letter at a time."""
    inputs, _ = spec.split("->")
    names = sorted(set(inputs) - {","})
    return sum(1 for _ in product(*(range(sizes[x]) for x in names)))


def rule_pair(spec, sizes):
    names = set(spec.replace("->", "").replace(",", ""))
    return int(np.prod([sizes[x] for x in names]))


def plans(dims):
    """Every order of a chain with these dimensions: returns {written plan: multiplications}."""

    @cache
    def best(i, j):
        if j == i + 1:
            return [(f"M{i}", 0)]
        out = []
        for k in range(i + 1, j):
            for left, a in best(i, k):
                for right, b in best(k, j):
                    out.append((f"({left} {right})", a + b + dims[i] * dims[k] * dims[j]))
        return out

    return dict(best(0, len(dims) - 1))


def chain_dp(dims):
    n = len(dims) - 1
    table = np.zeros((n + 1, n + 1), dtype=np.int64)
    for span in range(2, n + 1):
        for i in range(n - span + 1):
            j = i + span
            table[i, j] = min(table[i, k] + table[k, j] + dims[i] * dims[k] * dims[j] for k in range(i + 1, j))
    return int(table[0, n])


def flops(spec, arrays, optimize):
    report = np.einsum_path(spec, *arrays, optimize=optimize)[1]
    return float(next(line for line in report.splitlines() if "Optimized FLOP" in line).split()[-1])


if __name__ == "__main__":
    sizes = {"a": 3, "b": 4, "c": 5}
    for spec in ("ab,bc->ac", "ab,bc->a", "ab,bc->", "ab,ab->", "a,b->ab"):
        print(f"{spec:10s} counted {counted_pair(spec, sizes):4d}  rule {rule_pair(spec, sizes):4d}")

    dims = (50, 4, 60, 3, 40)
    all_plans = plans(dims)
    for name, cost in sorted(all_plans.items(), key=lambda kv: kv[1]):
        print(f"{name:22s} {cost:8d}")
    naive = int(np.prod(dims))
    print("no plan, all five letters at once:", naive)
    print("best against worst:", max(all_plans.values()) / min(all_plans.values()))
    print("best against no plan:", naive / min(all_plans.values()))
    print("left to right against best:", all_plans["(((M0 M1) M2) M3)"] / min(all_plans.values()))
    print("dynamic programme:", chain_dp(dims))

    rng = np.random.default_rng(0)
    arrays = [rng.normal(size=(dims[i], dims[i + 1])) for i in range(4)]
    spec = "ab,bc,cd,de->ae"
    print("einsum_path, optimal:", flops(spec, arrays, "optimal"), " twice the best:", 2 * min(all_plans.values()))
    print("einsum_path, greedy: ", flops(spec, arrays, "greedy"))

    rng = np.random.default_rng(1)
    worse, trials, worst = 0, 500, None
    for _ in range(trials):
        d = tuple(int(x) for x in rng.integers(2, 60, size=6))
        arrs = [np.zeros((d[i], d[i + 1])) for i in range(5)]
        g = flops("ab,bc,cd,de,ef->af", arrs, "greedy")
        o = flops("ab,bc,cd,de,ef->af", arrs, "optimal")
        if g > o * 1.001:
            worse += 1
            if worst is None or g / o > worst[0]:
                worst = (g / o, d)
    print(f"greedy worse than optimal on {worse} of {trials} random chains of five;")
    print(f"worst ratio {worst[0]:.2f} at {worst[1]}")

    d = worst[1]
    arrs = [np.zeros((d[i], d[i + 1])) for i in range(5)]
    print("worst chain, greedy path: ", np.einsum_path("ab,bc,cd,de,ef->af", *arrs, optimize="greedy")[0][1:])
    print("worst chain, optimal path:", np.einsum_path("ab,bc,cd,de,ef->af", *arrs, optimize="optimal")[0][1:])
    print("worst chain, by the rule, best:", chain_dp(d))

    big = (400, 40, 800, 20, 600)
    arrays = [rng.normal(size=(big[i], big[i + 1])) for i in range(4)]
    costs = plans(big)
    print("big chain, cost by the rule:", {k: costs[k] for k in ("((M0 (M1 M2)) M3)", "((M0 M1) (M2 M3))")})
    print("ratio:", round(costs["((M0 M1) (M2 M3))"] / costs["((M0 (M1 M2)) M3)"], 1))
    start = time.perf_counter()
    best_run = (arrays[0] @ (arrays[1] @ arrays[2])) @ arrays[3]
    best_time = time.perf_counter() - start
    start = time.perf_counter()
    worst_run = (arrays[0] @ arrays[1]) @ (arrays[2] @ arrays[3])
    worst_time = time.perf_counter() - start
    print(f"best order on the laptop: {best_time:.4f} s, worst order: {worst_time:.4f} s")
    print(f"ratio {worst_time / best_time:.1f}")
    print("same answer, relative gap:", (np.abs(best_run - worst_run).max() / np.abs(best_run).max()).round(15))
