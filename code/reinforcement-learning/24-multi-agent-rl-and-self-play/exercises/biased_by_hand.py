"""Exercise 1: the biased game's equilibrium checked column by column, and two best responses."""
import numpy as np
from _load import load

ns = load("s05_lp.py")
A, p = ns["BIASED"], np.array([0.25, 0.5, 0.25])
print("each column's payoff to the row player against (1/4, 1/2, 1/4):", p @ A)
print("each row's payoff against (1/4, 1/2, 1/4):", A @ p)
for q in ([1 / 3, 1 / 3, 1 / 3], [0.5, 0.25, 0.25]):
    a, v = ns["best_response"](A, np.array(q))
    print(f"best response to {np.round(q, 3)}: {ns['NAMES'][a]}, earning {v:+.3f}; exploitability of both playing it "
          f"{ns['exploitability'](A, np.array(q), np.array(q)):.3f}")
