"""A month of usage on a flat-price plan, generated: tokens per subscriber are lognormal, so
most use little and a few use a great deal. Every input here is invented."""
import math
import random

SUBSCRIBERS = 10_000
MEDIAN = 2.0e6      # tokens in a month for the median subscriber
SIGMA = 1.9         # spread of log usage
PRICE = 20.0        # dollars a month, whatever the usage
COST = 2.0          # dollars to serve a million tokens, blended, after caching


def usage(n=SUBSCRIBERS, median=MEDIAN, sigma=SIGMA, seed=10):
    rng = random.Random(seed)
    return sorted(rng.lognormvariate(math.log(median), sigma) for _ in range(n))


def pct(xs, q):
    """The q-th percentile of a sorted list, by nearest rank."""
    return xs[max(0, math.ceil(q / 100 * len(xs)) - 1)]


tokens = usage()
mean = sum(tokens) / len(tokens)
print(f"{len(tokens):,} subscribers, tokens in the month (millions):")
for q in (10, 50, 90, 99):
    print(f"  {q}th percentile {pct(tokens, q) / 1e6:9.2f}")
print(f"  mean            {mean / 1e6:9.2f}")
print(f"  heaviest        {tokens[-1] / 1e6:9.2f}")
