"""Exercise 7: keep the subtree after our move and the opponent's reply. How many of the iterations are already
there at the next move?"""
import numpy as np
from _load import load

ns = load("s06_games.py")
rng, kept = np.random.default_rng(0), []
for _ in range(20):
    state = ns["ConnectK"](4, 5, 4, gravity=True)
    while state.winner() is None:
        move, root = ns["mcts"](state, 1000, rng)
        state = state.play(move)
        if state.winner() is not None:
            break
        reply = rng.choice(state.legal())
        child = root.children[move].children.get(reply)
        kept.append(child.visits if child is not None else 0)
        state = state.play(reply)
print(f"{len(kept)} moves: the subtree after our move and the reply already holds a median of "
      f"{np.median(kept):.0f} iterations of 1000 (mean {np.mean(kept):.0f}, largest {max(kept)})")
