"""Exercise 2 and a failure: one sign changed in the backup. Each node now scores the result for the player to move
in it, the opponent of the one who chose it."""
import numpy as np
from _load import load

ns = load("s06_games.py", [("node.total += 0.5 + 0.5 * winner * -node.game.player",
                            "node.total += 0.5 + 0.5 * winner * node.game.player")])
rng = np.random.default_rng(0)
position = ns["ConnectK"](3, 3, 3).play(4).play(0).play(8)
move, root = ns["mcts"](position, 1000, rng)
print("visits " + " ".join(f"{m}:{ch.visits} ({ch.total / ch.visits:.3f})" for m, ch in sorted(root.children.items()))
      + f"; plays {move}; solver {ns['move_values'](position)}")
w, d, lost = ns["match"](lambda g, r: ns["mcts"](g, 1000, r)[0], lambda g, r: r.choice(g.legal()), 100, rng)
print(f"against random, 1000 iterations: won {w}, drew {d}, lost {lost} of 100")
