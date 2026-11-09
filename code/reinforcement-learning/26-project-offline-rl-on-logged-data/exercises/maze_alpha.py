"""Exercise 6: the maze with CQL's alpha from 0.01 to 10, and fitted Q restricted to the moves the log tried."""
import numpy as np
from _load import load

ns = load("s11_maze.py")
rng = np.random.default_rng(0)
log = ns["collect"]((0, 0), ns["to_corner"], 60, rng) + ns["collect"]((3, 3), ns["to_goal"], 20, rng)
for alpha in (0.01, 0.1, 1.0, 10.0):
    print(f"CQL alpha {alpha}: {ns['play'](ns['fitted_q'](log, alpha=alpha))} steps")
tried = ns["tables"](log)[5] > 0
print(f"fitted Q, untried moves forbidden: {ns['play'](np.where(tried, ns['fitted_q'](log), -np.inf))} steps")
