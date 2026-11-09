"""Weekend problem: one bad machine among n. A test replays a saved interval on a group and compares it with a
clean result; it fails if the bad machine is in the group and its fault fires (probability p per test)."""
import math
import random


def halve(n, bad, p, rng, repeat=1):
    """Adaptive halving; each test is repeated `repeat` times, and the group is suspect if any repeat fails."""
    group, tests = list(range(n)), 0
    while len(group) > 1:
        half = group[: len(group) // 2]
        tests += repeat
        fails = any(bad in half and rng.random() < p for _ in range(repeat))
        group = half if fails else group[len(group) // 2 :]
    return group[0] == bad, tests


n, trials = 1024, 4000
print(f"n {n}: log2 n = {math.log2(n):.0f} rounds; one at a time needs up to {n - 1} tests")
for p, repeat in ((1.0, 1), (0.5, 1), (0.5, 4), (0.1, 4), (0.1, 20)):
    rng = random.Random(7)
    found = [halve(n, rng.randrange(n), p, rng, repeat) for _ in range(trials)]
    print(f"p {p:.1f}  repeats {repeat:2d}  tests {found[0][1]:3d}  found the machine in "
          f"{sum(ok for ok, _ in found) / trials:.3f} of trials")
