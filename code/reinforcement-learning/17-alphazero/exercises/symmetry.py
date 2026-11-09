"""Exercise 7: the eight symmetries of the square board as data. Every self-play example is stored eight times,
rotated and reflected, its search policy moved with it. Compared with the plain loop of the same seed."""
import numpy as np
from _load import load

ns = load("s09_noise.py")
plain_self_play = ns["self_play"]


def symmetries(planes, pi):
    """The eight rotations and reflections of (planes, pi), pi laid out as the 3 x 3 board."""
    board = pi.reshape(3, 3)
    out = []
    for k in range(4):
        for flip in (False, True):
            p, b = np.rot90(planes, k, axes=(1, 2)), np.rot90(board, k)
            if flip:
                p, b = p[:, :, ::-1], b[:, ::-1]
            out.append((np.ascontiguousarray(p), np.ascontiguousarray(b).ravel()))
    return out


def augmented_self_play(*args, **kwargs):
    examples, final = plain_self_play(*args, **kwargs)
    return [(p, q, z) for planes, pi, z in examples for p, q in symmetries(planes, pi)], final


plain = ns["trained"](0)[1]
ns["self_play"] = augmented_self_play
augmented = []
ns["alphazero"](0, log=lambda *row: augmented.append(row))
for label, log in (("plain", plain), ("eight symmetries", augmented)):
    print(f"{label:16s}: wrong in " + " ".join(f"{row[3]:.0%}" for row in log[4::5]) + " raw at iterations 5, 10, 15, "
          "20; " + " ".join(f"{row[4]:.0%}" for row in log[4::5]) + " with search")
