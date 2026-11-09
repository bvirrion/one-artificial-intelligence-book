"""Exercise 6: playouts that take an immediate win when there is one, on four in a row; what they cost per second,
and what they change. The speeds are measured on this machine and vary from run to run."""
import time

import numpy as np
from _load import load

ns = load("s07_four.py")
plain = ns["playout"]


def smart(game, rng):
    """A random playout, except that a move which wins at once is always played."""
    while (w := game.winner()) is None:
        moves = game.legal()
        nexts = [game.play(m) for m in moves]
        wins = [g for g in nexts if g.winner() == game.player]
        game = wins[0] if wins else nexts[rng.integers(len(nexts))]
    return w


board, rng = ns["ConnectK"](4, 5, 4, gravity=True), np.random.default_rng(0)
ns["solve"](board)
positions = ns["board_positions"](board, 40, rng)
for name, fn in (("plain", plain), ("one-ply win check", smart)):
    ns["playout"] = fn
    start, count, clock_rng = time.time(), 0, np.random.default_rng(1)  # its own generator: the count varies
    while time.time() - start < 2:
        fn(board, clock_rng)
        count += 1
    search_rng = np.random.default_rng(2)  # the same for both kinds, so the error rates are reproducible
    rate = ns["error_rate"](lambda g, r=search_rng: ns["mcts"](g, 1000, r)[0], positions)
    print(f"{name:18s}: about {count / 2:,.0f} playouts a second from the empty board; "
          f"MCTS at 1000 iterations worse than the best in {rate:.0%} of 40")
