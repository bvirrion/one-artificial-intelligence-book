"""Error rate against playouts per move, for flat Monte Carlo and MCTS, on 100 tic-tac-toe positions and 40 of four
in a row. About four minutes."""
import numpy as np
from common import load, write_rows

ns = load("s07_four")
sets = {"ttt": ns["test_positions"](100)}
board = ns["ConnectK"](4, 5, 4, gravity=True)
ns["solve"](board)
sets["four"] = ns["board_positions"](board, 40, np.random.default_rng(0))
budgets = (10, 30, 100, 300, 1000, 3000)
rows = []
for n in budgets:
    row = [n]
    for positions in sets.values():
        rng = np.random.default_rng(n)
        row += [ns["error_rate"](lambda g, n=n, rng=rng: ns["flat_monte_carlo"](g, n, rng)[0], positions),
                ns["error_rate"](lambda g, n=n, rng=rng: ns["mcts"](g, n, rng)[0], positions)]
    rows.append(row)
    print(row, flush=True)
write_rows("error.csv", ["playouts", "ttt_flat", "ttt_mcts", "four_flat", "four_mcts"], rows)
