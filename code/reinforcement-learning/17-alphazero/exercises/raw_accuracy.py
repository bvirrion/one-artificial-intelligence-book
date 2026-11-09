"""Exercise 3: accuracy on the net's own positions, against strength. For the full loop and the loop with neither
noise nor sampling: how often the raw net's top move is the search's most visited move on 40 of its own self-play
games, and how often it is worse than the best on the test positions."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
positions = ns["test_positions"](100)
DEFAULT = "alpha=0.5, epsilon=0.25, sampled=3"
for label, epsilon, sampled in (("noise and sampling", 0.25, 3), ("neither", 0.0, 0)):
    change = f"alpha=0.5, epsilon={epsilon}, sampled={sampled}"
    net = (ns["trained"](0, DEFAULT, change) if change != DEFAULT else ns["trained"](0))[0]
    rng = np.random.default_rng(3)
    examples = [e for _ in range(40) for e in ns["self_play"](net, 50, rng, 0.5, epsilon, sampled)[0]]
    hits = []
    for planes, pi, _ in examples:
        logits = net(ns["torch"].from_numpy(planes)[None])[0][0].detach().numpy()
        logits[planes.sum(0).ravel() > 0] = -np.inf  # occupied cells are not moves
        hits.append(int(np.argmax(logits)) == int(np.argmax(pi)))
    wrong = ns["error_rate"](lambda g, net=net: ns["raw_move"](net, g), positions)
    print(f"{label:18s}: top move = most visited on {np.mean(hits):.0%} of {len(hits)} own positions; "
          f"worse than the best on {wrong:.0%} of the test positions")
