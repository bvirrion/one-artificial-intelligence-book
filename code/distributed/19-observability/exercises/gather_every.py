"""Exercise 6: how often to gather the step times. A gather of a few bytes costs about its latency; at a thousand
ranks a ring takes 999 such rounds, a tree about ten."""
import math

ALPHA, STEP = 50e-6, 0.21  # assumed: 50 us per message round, a 210 ms step
for ranks in (4, 1000, 10_000):
    for name, rounds in (("ring", ranks - 1), ("tree", 2 * math.ceil(math.log2(ranks)))):
        cost = rounds * ALPHA
        every = math.ceil(cost / (0.001 * STEP))  # the smallest interval that keeps the cost under 0.1 % of the run
        print(f"{ranks:6,} ranks, {name}: {cost * 1000:7.2f} ms a gather; under 0.1 % if every {every:5d} steps")
