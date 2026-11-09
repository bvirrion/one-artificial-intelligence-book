"""Exercise 8: the trained net with more and more search: the test positions, and 100 games against the solver."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
net = ns["trained"](0)[0]
positions = ns["test_positions"](100)
for sims in (0, 10, 25, 50, 100, 200, 400):
    if sims == 0:
        choose = lambda g: ns["raw_move"](net, g)  # noqa: E731
    else:
        choose = lambda g, s=sims: ns["best_move"](ns["search"](g, lambda x: ns["evaluate"](net, x), s))  # noqa: E731
    print(f"{sims:3d} simulations: wrong in {ns['error_rate'](choose, positions):.0%} of 100; against the solver "
          f"won, drawn, lost {ns['match'](choose, 100, np.random.default_rng(1))}")
