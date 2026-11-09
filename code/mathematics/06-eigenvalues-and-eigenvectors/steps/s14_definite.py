"""The sign of x.T A x, and of what eigenvalues say about it."""
import numpy as np

forms = {
    "definite": np.array([[2.0, 1.0], [1.0, 3.0]]),
    "semidefinite": np.array([[1.0, 2.0], [2.0, 4.0]]),
    "indefinite": np.array([[1.0, 2.0], [2.0, 1.0]]),
}
rng = np.random.default_rng(2)
xs = rng.normal(size=(100_000, 2))
xs = xs / np.linalg.norm(xs, axis=1, keepdims=True)
for name, A in forms.items():
    q = ((xs @ A) * xs).sum(axis=1)
    values = np.linalg.eigvalsh(A).round(4)
    print(f"{name:<13} eigenvalues {values}, x.T A x on unit vectors: {q.min():.4f} to {q.max():.4f}")

X = rng.normal(size=(50, 6))
values = np.linalg.eigvalsh(X.T @ X)
print("X.T @ X, smallest eigenvalue:", values.min().round(4))
Y = rng.normal(size=(3, 6))
print("Y.T @ Y with fewer rows than columns:", np.linalg.eigvalsh(Y.T @ Y).round(4))
