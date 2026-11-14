"""The whole plan's gross margin, and where it goes: subscribers in bands of usage, from the
lightest half to the heaviest one per cent. Every input here is invented."""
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


def gross_margin(revenue, cost):
    return (revenue - cost) / revenue


def band(tokens, lo, hi, price=PRICE, cost=COST):
    """Revenue and cost of the subscribers between two percentiles of usage."""
    part = tokens[round(lo / 100 * len(tokens)):round(hi / 100 * len(tokens))]
    return len(part), price * len(part), sum(part) / 1e6 * cost


tokens = usage()
print("band      subscribers   revenue      cost    margin")
for lo, hi in ((0, 50), (50, 90), (90, 99), (99, 100)):
    n, rev, cost = band(tokens, lo, hi)
    print(f"{lo:2}-{hi:3}%  {n:9,}  {rev:9,.0f} {cost:9,.0f} {rev - cost:9,.0f}")
n, rev, cost = band(tokens, 0, 100)
print(f"plan      {n:9,}  {rev:9,.0f} {cost:9,.0f} {rev - cost:9,.0f}")
print(f"gross margin {gross_margin(rev, cost):.1%}; the heaviest 1% cause"
      f" {band(tokens, 99, 100)[2] / cost:.1%} of the cost")
