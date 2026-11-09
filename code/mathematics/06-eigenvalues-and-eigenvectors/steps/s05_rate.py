"""How fast does the direction settle? Measure, and compare with two eigenvalues."""
import numpy as np


def errors(A, steps):
    values, vectors = np.linalg.eigh(A)
    top = vectors[:, -1]
    v = np.array([1.0, 0.3])
    out = []
    for _ in range(steps):
        v = A @ v
        v = v / np.linalg.norm(v)
        out.append(abs(v[0] * top[1] - v[1] * top[0]))
    return np.array(out), values


for name, A in (("A", np.array([[2.0, 1.0], [1.0, 3.0]])), ("B", np.array([[4.0, 1.0], [1.0, 3.5]]))):
    err, values = errors(A, 12)
    slope = np.polyfit(np.arange(12), np.log(err), 1)[0]
    print(f"{name}: eigenvalues {values.round(4)}, ratio {values[0] / values[1]:.4f}")
    print(f"   measured factor per step {np.exp(slope):.4f}")
    print(f"   errors {err[[0, 3, 7, 11]]}")
