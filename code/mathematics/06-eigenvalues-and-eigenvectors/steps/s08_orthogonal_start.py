"""Start exactly orthogonal to the top eigenvector."""
import numpy as np

D = np.diag([3.0, 1.0])
v = np.array([0.0, 1.0])
for _ in range(200):
    v = D @ v
    v = v / np.linalg.norm(v)
print("diagonal, after 200 steps:", v, " Rayleigh", v @ D @ v)

A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
values, vectors = np.linalg.eigh(A)
v = vectors[:, 0].copy()
print("start on the second eigenvector, top component:", vectors[:, 1] @ v)
for k in range(1, 61):
    v = A @ v
    v = v / np.linalg.norm(v)
    if k in (1, 10, 20, 25, 30, 35, 40, 60):
        print(f"step {k:>2}: Rayleigh {v @ A @ v:.6f}, top component {vectors[:, 1] @ v:.3e}")
