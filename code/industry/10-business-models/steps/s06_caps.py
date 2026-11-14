"""Caps as the lever: a monthly token limit stops each subscriber's cost at the cap. The
margin, and the share of subscribers the cap touches, at three caps. Inputs are invented."""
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



def capped(tokens, cap):
    return [min(t, cap) for t in tokens]


tokens = usage()
print("cap (M tokens)   touched   tokens served   gross margin")
for cap in (None, 50e6, 25e6, 10e6):
    served = tokens if cap is None else capped(tokens, cap)
    n, rev, cost = band(served, 0, 100)
    touched = sum(t > cap for t in tokens) / n if cap else 0.0
    label = "none" if cap is None else f"{cap / 1e6:.0f}"
    print(f"{label:>14} {touched:9.1%} {sum(served) / sum(tokens):15.1%}"
          f" {gross_margin(rev, cost):14.1%}")
