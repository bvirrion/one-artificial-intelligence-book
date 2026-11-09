"""Exercise 2: Kuhn poker's information sets and pure strategies, and what two simple strategies guarantee."""
from _load import load

ns = load("s07_kuhn.py")
print("information sets:", len(ns["INFOSETS"][0]), "and", len(ns["INFOSETS"][1]), "; pure strategies:",
      sum(1 for _ in ns["pure_strategies"](0)), "and", sum(1 for _ in ns["pure_strategies"](1)))
always = {k: 1.0 for k in ns["INFOSETS"][0] + ns["INFOSETS"][1]}
print(f"first player always bets or calls: guaranteed {ns['guarantee'](always, 0):+.4f}")
print(f"second player always bets or calls: guaranteed {round(ns['guarantee'](always, 1), 10) + 0.0:+.4f}")
