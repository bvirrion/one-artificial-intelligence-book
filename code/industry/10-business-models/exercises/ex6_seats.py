"""Exercise 6: one enterprise of 500 users, sold two ways: a seat at $20 a month plus usage at a list
price of $6 per million tokens, or a flat seat at $60 with usage included. Usage is s03's, scaled to
500 users; serving costs $2 per million. Every input here is invented."""
from common import step

s = step("s03_usage.py")
users = s["usage"](n=500, seed=6)
tokens = sum(users) / 1e6
cost = tokens * s["COST"]
for name, revenue in (("seat + usage", 500 * 20 + tokens * 6.0), ("flat seat", 500 * 60.0)):
    print(f"{name:12}: customer pays ${revenue:9,.0f}, serving costs ${cost:9,.0f},"
          f" margin {(revenue - cost) / revenue:6.1%}")
heavy = max(users) / 1e6
print(f"heaviest user: {heavy:.0f}M tokens, ${20 + heavy * 6:,.0f} on seat + usage, $60 flat;"
      f" serving costs ${heavy * s['COST']:,.0f}")
light = sorted(users)[len(users) // 2] / 1e6
print(f"median user: {light:.1f}M tokens, ${20 + light * 6:.2f} on seat + usage, $60 flat")
