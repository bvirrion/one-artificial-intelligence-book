"""Exercise 5: the trained net of seed 0 with more simulations at test time than it was trained with."""
import numpy as np
from _load import load

ns = load("s11_budget.py")
ns["solve"](ns["board"]())
net, strong = ns["trained"](0)[0], ns["positions"](200, True, 2)
for simulations in (50, 200, 800):
    choose = ns["searcher"](net, simulations)
    won, drawn, lost = ns["match"](choose, 40, np.random.default_rng(0))
    print(f"{simulations:3d} simulations: move accuracy {ns['accuracy'](choose, strong):.0%} strong; against the "
          f"solver won {won}, drawn {drawn}, lost {lost}")
