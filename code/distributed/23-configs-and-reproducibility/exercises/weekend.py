"""Weekend problem: the bisect budget. n candidate changes, k culprits that fail only together; each test is a run.
Count the runs ddmin needs, against testing each change alone and against trying every pair."""
from itertools import combinations
from statistics import mean

from lab.configs import ddmin


def runs(n, culprits):
    count = 0

    def fails(subset):
        nonlocal count
        count += 1
        return culprits <= set(subset)
    found = ddmin(list(range(n)), fails)
    assert set(found) == culprits, (n, culprits, found)
    return count


print("Part I: one culprit")
for n in (8, 16, 32, 64, 128):
    counts = [runs(n, {c}) for c in range(n)]
    print(f"  n = {n:3d}: ddmin {min(counts)} to {max(counts)} runs, mean {mean(counts):.1f}; "
          f"each alone {(n + 1) / 2:.1f} on average, {n} at worst")

print("Part II: a pair that fails only together")
for n in (8, 16, 32, 64):
    counts = [runs(n, set(pair)) for pair in combinations(range(n), 2)]
    print(f"  n = {n:3d}: ddmin {min(counts)} to {max(counts)} runs, mean {mean(counts):.1f}; "
          f"every pair {n * (n - 1) // 2}; each alone finds nothing")

print("Part III: k culprits that fail only all together, n = 16")
for k in (1, 2, 4, 8, 16):
    counts = [runs(16, set(range(0, 16, 16 // k))), runs(16, set(range(k)))]
    print(f"  k = {k:2d}: spread out {counts[0]} runs, side by side {counts[1]} runs")
