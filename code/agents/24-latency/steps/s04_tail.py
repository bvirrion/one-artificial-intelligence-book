import math
import random

SLOW = 0.01  # one call in a hundred waits out a 2-second timeout and is retried (ASSUMED)


def call(rng):
    """One call's seconds: a lognormal around 0.3 s, and now and then a timeout first."""
    return 0.3 * math.exp(0.4 * rng.gauss(0, 1)) + (2.0 if rng.random() < SLOW else 0.0)


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


rng = random.Random(4)
print("calls in parallel   mean    p50    p95    p99   (seconds until the slowest returns)")
for k in (1, 2, 4, 8, 16, 32):
    turns = [max(call(rng) for _ in range(k)) for _ in range(10_000)]
    print(f"{k:17} {sum(turns) / len(turns):6.3f} {quantile(turns, 0.5):6.3f}"
          f" {quantile(turns, 0.95):6.3f} {quantile(turns, 0.99):6.3f}")
print(f"chance a turn of 32 calls meets a timeout: 1 - 0.99^32 = {1 - (1 - SLOW) ** 32:.3f}")
