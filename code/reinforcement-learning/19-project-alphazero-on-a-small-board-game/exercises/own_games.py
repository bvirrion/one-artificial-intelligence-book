"""Exercise 4: move accuracy on a third set, positions from the net's own self-play, against the two sets of s02."""
import numpy as np
from _load import load

ns = load("s11_budget.py")


def own_positions(net, n, rng, sampled=4):
    """Positions where the choice matters, met in self-play as s05 plays it: noise at the root, the first moves
    drawn in proportion to the visits."""
    found = []
    while len(found) < n:
        game, played = ns["board"](), 0
        while game.winner() is None:
            if len(set(ns["move_values"](game).values())) > 1:
                found.append(game)
            root = ns["search"](game, lambda g: ns["evaluate"](net, g), 50, noise=(1.0, 0.25, rng))
            moves = list(root.children)
            visits = np.array([root.children[m].visits for m in moves], dtype=float)
            move = rng.choice(moves, p=visits / visits.sum()) if played < sampled else moves[visits.argmax()]
            game, played = game.play(int(move)), played + 1
    return found[:n]


ns["solve"](ns["board"]())
net = ns["trained"](0)[0]
sets = {"random play": ns["positions"](200, False, 1), "strong play": ns["positions"](200, True, 2),
        "own games": own_positions(net, 200, np.random.default_rng(5))}
for name, choose in (("net alone", lambda g: ns["raw_move"](net, g)), ("net + 50", ns["searcher"](net))):
    print(f"{name:9s}: " + ", ".join(f"{ns['accuracy'](choose, s):.0%} on {k}" for k, s in sets.items()))
