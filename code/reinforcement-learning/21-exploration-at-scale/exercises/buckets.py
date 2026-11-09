"""Exercise 3: how many buckets the hash of s06 gives the 121 cells of the maze, for 4, 8, 16 and 32 bits, and which
cells share a bucket with the start or the goal."""
import numpy as np
import torch
from _load import load

ns = load("s06_hash.py")
cells = torch.tensor(ns["Maze"](1, 0).observe(ns["CENTRES"]), dtype=torch.float32)
for bits in (4, 8, 16, 32):
    hashing = ns["HashCount"](121, bits=bits)
    keys = (((cells @ hashing.projection) > 0).long() * hashing.powers).sum(-1).numpy()
    sizes = np.unique(keys, return_counts=True)[1]
    start, goal = keys[1 * 11 + 1], keys[10 * 11]  # cells (0.1, 0.1) and (1.0, 0.0): index 11 x + y
    print(f"{bits:2d} bits: {len(sizes):3d} buckets for 121 cells, the largest holds {sizes.max()}; "
          f"the start shares with {(keys == start).sum() - 1}, the goal with {(keys == goal).sum() - 1}")
