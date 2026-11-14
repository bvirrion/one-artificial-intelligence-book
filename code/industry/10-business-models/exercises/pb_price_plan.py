"""Problem: price a plan. Twenty thousand subscribers with lognormal usage; a cost per token that
depends on the share of input served from the cache; two prices. Find the break-even cap, the cap
at which the subscriber at the cap pays exactly what serving costs, and what caps do to the plan.
Every input here is invented."""
import math

from common import step

s = step("s06_caps.py")
N, MEDIAN, SIGMA, SEED = 20_000, 3.0e6, 1.7, 7
INPUT_SHARE = 0.8                               # of tokens
MISS, HIT, OUTPUT = 1.00, 0.10, 5.00            # $ per million tokens to serve
PRICES = (20.0, 40.0)


def cost_per_m(hit_rate):
    return INPUT_SHARE * ((1 - hit_rate) * MISS + hit_rate * HIT) + (1 - INPUT_SHARE) * OUTPUT


def plan(tokens, price, cost, cap=None):
    served = tokens if cap is None else s["capped"](tokens, cap)
    n, rev, c = s["band"](served, 0, 100, price=price, cost=cost)
    return s["gross_margin"](rev, c), (sum(t > cap for t in tokens) / n if cap else 0.0)


tokens = s["usage"](n=N, median=MEDIAN, sigma=SIGMA, seed=SEED)
c0, c = cost_per_m(0.0), cost_per_m(0.7)
print(f"1. cost per million, no cache: ${c0:.3f}")
print(f"2. with 70% cache hits: ${c:.3f}")
p50, p99 = s["pct"](tokens, 50), s["pct"](tokens, 99)
print(f"3. median {p50 / 1e6:.2f}M, mean {sum(tokens) / N / 1e6:.2f}M, 99th percentile {p99 / 1e6:.1f}M tokens")
print(f"4. median subscriber's margin at $20: {1 - p50 / 1e6 * c / 20:.1%}")
for price in PRICES:
    print(f"5-6. plan margin at ${price:.0f}, no cap: {plan(tokens, price, c)[0]:.1%}")
_, rev, cost = s["band"](tokens, 0, 100, price=20, cost=c)
print(f"7. heaviest 1% cause {s['band'](tokens, 99, 100, price=20, cost=c)[2] / cost:.1%} of the cost")
for price in PRICES:
    cap = price / c * 1e6
    m, touched = plan(tokens, price, c, cap)
    print(f"8-12. ${price:.0f}: break-even cap {cap / 1e6:.2f}M tokens, touches {touched:.1%},"
          f" plan margin {m:.1%}; 99th percentile above it: {p99 > cap}")
c3 = cost_per_m(0.3)
cap20 = 20 / c * 1e6
print(f"14. cache hits fall to 30%: ${c3:.3f} a million, break-even cap {20 / c3:.2f}M tokens")
print(f"15. old cap at the new cost, $20: plan margin {plan(tokens, 20, c3, cap20)[0]:.1%}")
lo, hi = 1e5, 1e9
for _ in range(60):
    mid = math.sqrt(lo * hi)
    lo, hi = (mid, hi) if plan(tokens, 20, c, mid)[0] > 0.5 else (lo, mid)
m, touched = plan(tokens, 20, c, lo)
print(f"16-17. cap for a 50% margin at $20: {lo / 1e6:.2f}M tokens (margin {m:.1%}), touches {touched:.1%}")
