"""Project a vector on one direction. What is left over is at a right angle."""
import numpy as np

y = np.array([3.0, 1.0, 2.0])
a = np.array([1.0, 1.0, 1.0])

t = (a @ y) / (a @ a)
p = t * a
r = y - p
print("t:", t, " projection:", p, " residual:", r)
print("a @ r:", a @ r)

for s in (t - 0.5, t, t + 0.5):
    print(f"t = {s:.4f}: length of y - t a = {np.linalg.norm(y - s * a):.4f}")
