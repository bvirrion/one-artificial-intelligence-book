"""Exercise 3: play the child with the highest mean result instead of the most visits."""
import numpy as np
from _load import load

ns = load("s05_search.py")
positions = ns["test_positions"](100)
for n in (30, 100, 1000):
    rates = []
    for rule in ("visits", "mean"):
        rng = np.random.default_rng(0)

        def choose(g, n=n, rule=rule, rng=rng):
            root = ns["mcts"](g, n, rng)[1]
            key = (lambda m: root.children[m].visits) if rule == "visits" else \
                (lambda m: root.children[m].total / root.children[m].visits)
            return max(root.children, key=key)

        rates.append(ns["error_rate"](choose, positions))
    print(f"{n:4d} iterations: worse than the best in {rates[0]:.0%} by most visits, {rates[1]:.0%} by highest mean")
