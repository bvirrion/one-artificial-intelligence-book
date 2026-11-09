"""Exercise 5: tic-tac-toe against the solver with more iterations per move."""
import numpy as np
from _load import load

ns = load("s06_games.py")
for n in (1000, 3000):  # about 30 s and 90 s
    rng = np.random.default_rng(0)
    w, d, lost = ns["match"](lambda g, r, n=n: ns["mcts"](g, n, r)[0], ns["perfect"], 100, rng)
    print(f"MCTS {n} iterations against the solver: won {w}, drew {d}, lost {lost} of 100")
