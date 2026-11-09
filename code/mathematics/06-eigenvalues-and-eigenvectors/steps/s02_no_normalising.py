"""The same loop, left running."""
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
v = np.array([1.0, 0.0])
norm_gone, vector_gone = False, False
with np.errstate(over="ignore", invalid="ignore"):
    for k in range(1, 601):
        v = A @ v
        norm = np.linalg.norm(v)
        d = v / norm
        if k == 100:
            print(f"step {k}: v = {v}, norm = {norm:.4g}, direction = {d}")
        if np.isinf(norm) and not norm_gone:
            norm_gone = True
            print(f"step {k}: v = {v}, norm = {norm}, direction = {d}")
        if np.isinf(v).any() and not vector_gone:
            vector_gone = True
            print(f"step {k}: v = {v}, norm = {norm}, direction = {d}")
