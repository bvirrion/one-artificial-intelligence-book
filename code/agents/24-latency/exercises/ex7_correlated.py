"""Exercise 7: the timeouts of s04 come from one backend that all k calls share: in one turn
in a hundred all its calls wait 2 s (correlated), against each call waiting on its own."""
import math
import random


def q(xs, p):
    return sorted(xs)[int(p * len(xs))]


for k in (1, 2, 4, 8, 16, 32):
    row = []
    for shared in (False, True):
        rng, turns = random.Random(4), []
        for _ in range(10_000):
            slow_turn = rng.random() < 0.01
            calls = [0.3 * math.exp(0.4 * rng.gauss(0, 1))
                     + (2.0 if (slow_turn if shared else rng.random() < 0.01) else 0.0)
                     for _ in range(k)]
            turns.append(max(calls))
        row.append(f"p95 {q(turns, .95):.3f}, p99 {q(turns, .99):.3f}")
    print(f"k {k:2}: independent {row[0]};  shared {row[1]}")
