"""Exercise 7: the break-even utilisation over a five-year life when the rental price falls
by a fixed share each year (invented rates)."""
from common import step

s = step("s08_breakeven.py")
start = s["RENT"]["256-GPU cluster"]
for fall in (0.0, 0.15, 0.30):
    prices = [start * (1 - fall) ** y for y in range(5)]
    mean = sum(prices) / len(prices)
    print(f"rent falls {fall:.0%} a year: mean ${mean:.2f}, last year ${prices[-1]:.2f}; "
          f"own 5 yr breaks even at {s['own'][5] / mean:.0%}")
