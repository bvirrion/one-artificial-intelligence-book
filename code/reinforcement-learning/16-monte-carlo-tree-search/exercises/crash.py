"""Exercise 4 and a failure: selection without the check that the node has children."""
import numpy as np
from _load import load

ns = load("s05_search.py", [("while not node.untried and node.children:", "while not node.untried:")])
position = ns["ConnectK"](3, 3, 3).play(4).play(0).play(8)
for n in (10, 100, 1000):
    try:
        move, _ = ns["mcts"](position, n, np.random.default_rng(0))
        print(f"{n} iterations: plays {move}")
    except ValueError as error:
        print(f"{n} iterations: ValueError: {error}")
