"""Newton's step solves a quadratic in one move."""
import numpy as np

rng = np.random.default_rng(0)
M = rng.normal(size=(5, 5))
H = M.T @ M + np.eye(5)
b = rng.normal(size=5)


def grad(x):
    return H @ x - b


x = rng.normal(size=5)
print("eigenvalues of H:", np.linalg.eigvalsh(H).round(2))
print("|g| before:", np.linalg.norm(grad(x)))
x = x - np.linalg.solve(H, grad(x))
print("|g| after one step:", np.linalg.norm(grad(x)))
