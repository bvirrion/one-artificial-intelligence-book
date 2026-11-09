"""Exercise 8: how many hot spares? While a machine is repaired, others fail: the number of failures in one repair
time is Poisson with mean n r / m. The spares s needed so that a failure finds none free with probability below
1 per cent, by the formula; the simulator's overhead at each s is chapter's listing s11."""
import math


def tail(mean, s):
    """P(more than s failures in one repair time)."""
    return 1 - sum(math.exp(-mean) * mean**k / math.factorial(k) for k in range(s + 1))


n, m = 1000, 1700.0
for repair in (6.0, 24.0, 72.0):
    mean = n * repair / m
    s = next(s for s in range(1000) if tail(mean, s) < 0.01)
    print(f"repair {repair:4.0f} h: {mean:5.1f} failures in a repair time on average;"
          f" spares for under 1 %: {s}; P(none free) at 24 spares {tail(mean, 24):.4f}")
