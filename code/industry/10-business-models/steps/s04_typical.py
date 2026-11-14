"""The plan's margin worked out for a typical subscriber, the median one, as a pitch would put
it. Every input here is invented."""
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
typical = pct(tokens, 50)
cost = typical / 1e6 * COST
print(f"typical subscriber: {typical / 1e6:.2f}M tokens, costs ${cost:.2f} to serve,"
      f" pays ${PRICE:.2f}")
print(f"margin on the typical subscriber: {(PRICE - cost) / PRICE:.0%}")
