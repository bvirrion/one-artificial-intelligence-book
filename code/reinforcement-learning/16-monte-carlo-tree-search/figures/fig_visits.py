"""Visits at the root after 1000 iterations from the position of s01, beside the solver's value of each move."""
import numpy as np
from common import load, write_rows

ns = load("s05_search")
position = ns["ConnectK"](3, 3, 3).play(4).play(0).play(8)
_, root = ns["mcts"](position, 1000, np.random.default_rng(0))
values = ns["move_values"](position)
write_rows("visits.csv", ["move", "visits", "mean", "value", "draws", "losses"],
           [[m, root.children[m].visits, root.children[m].total / root.children[m].visits, values[m],
             root.children[m].visits if values[m] == 0 else 0, root.children[m].visits if values[m] < 0 else 0]
            for m in sorted(values)])
