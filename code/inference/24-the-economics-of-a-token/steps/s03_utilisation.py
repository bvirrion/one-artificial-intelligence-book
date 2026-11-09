"""Utilisation as chapter 15 left it: a worker of 32 slots runs at 6 requests a second
within its latency target with 49 % of its slots in use; a fortnight's demand of 40 a
second on average is served by 12.4 workers on average when autoscaled, or 19 when fixed.
What share of the slots the fleet pays for holds a request?"""

SLOTS_AT_TARGET = 0.49  # chapter 15: share of slots in use at its capacity
CAPACITY, MEAN_DEMAND = 6.0, 40.0  # requests a second: a worker's, the fleet's mean
needed = MEAN_DEMAND / CAPACITY  # workers' worth of demand
fleets = (("exactly enough workers", needed), ("autoscaled fleet", 12.4), ("fixed fleet", 19))
for name, workers in fleets:
    u = SLOTS_AT_TARGET * needed / workers
    print(f"{name:22}: {workers:5.2f} workers, {u:5.1%} of slots used, cost x{1 / u:.1f}")
