"""Simulated: 1,000 workers, a step every 210 ms. Worker 617 is slow on one step in a hundred. Each worker-step makes a
trace; we keep one in N, or every trace slower than 500 ms. The chance of keeping a trace of the slow worker within an
hour, and the traces kept per hour."""
import numpy as np

STEPS_PER_HOUR, WORKERS, SLOW_SHARE = round(3600 / 0.21), 1000, 0.01
rng = np.random.default_rng(3)
print(f"{STEPS_PER_HOUR:,} steps an hour; the slow worker is slow about {STEPS_PER_HOUR * SLOW_SHARE:.0f} times")
print("         keep        chance in an hour (formula, simulated)   traces kept an hour")
for n in (100, 1000, 10_000, 100_000):
    p = SLOW_SHARE / n  # a given step of the slow worker is both slow and kept
    formula = 1 - (1 - p) ** STEPS_PER_HOUR
    simulated = np.mean(rng.binomial(STEPS_PER_HOUR, p, 20_000) > 0)
    kept = STEPS_PER_HOUR * WORKERS / n
    print(f"  1 in {n:7,}            {formula:.3f}  {simulated:.3f}             {kept:12,.0f}")
print(f"  slower than 500 ms       1.000  1.000             {STEPS_PER_HOUR * SLOW_SHARE:12,.0f}  (after each step)")
