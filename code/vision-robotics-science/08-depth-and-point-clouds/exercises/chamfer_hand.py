"""Exercise 3: the Chamfer distance of two small clouds by hand, in the plane, as squared
distances averaged over each cloud (the chapter's convention) and summed (Fan et al.'s)."""
import numpy as np

a = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
b = np.array([[0.0, 0.0], [1.0, 1.0]])
d = ((a[:, None] - b[None]) ** 2).sum(-1)                 # squared distances, (3, 2)
print("squared distances, rows a, columns b:", d.tolist())
ab, ba = d.min(1), d.min(0)
print(f"a to b: {ab.tolist()}, b to a: {ba.tolist()}")
print(f"averaged: {ab.mean():.4f} + {ba.mean():.4f} = {ab.mean() + ba.mean():.4f}")
print(f"summed: {ab.sum():.0f} + {ba.sum():.0f} = {ab.sum() + ba.sum():.0f}")
b2 = np.vstack([b, [[1.0, 0.0], [0.0, 1.0]]])
d2 = ((a[:, None] - b2[None]) ** 2).sum(-1)
print(f"b with a's two other points added: {d2.min(1).mean() + d2.min(0).mean():.4f}")
