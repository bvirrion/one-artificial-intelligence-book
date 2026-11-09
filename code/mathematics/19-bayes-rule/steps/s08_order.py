"""Updating flip by flip, in either order, gives the update in one go."""
import numpy as np

p = np.linspace(0, 1, 101)
flips = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]


def update(belief, flip):
    belief = belief * (p if flip else 1 - p)
    return belief / belief.sum()


forward = np.ones_like(p) / p.size
for flip in flips:
    forward = update(forward, flip)
backward = np.ones_like(p) / p.size
for flip in reversed(flips):
    backward = update(backward, flip)
at_once = p ** sum(flips) * (1 - p) ** (len(flips) - sum(flips))
at_once /= at_once.sum()
print("largest gap, forward against at once: ", np.abs(forward - at_once).max())
print("largest gap, backward against at once:", np.abs(backward - at_once).max())
