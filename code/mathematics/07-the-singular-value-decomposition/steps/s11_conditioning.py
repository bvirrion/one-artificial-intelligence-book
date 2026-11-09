"""Perturb b in A x = b, and measure how much x moves."""
import numpy as np


def hilbert(n):
    return np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])


rng = np.random.default_rng(4)
print(f"{'n':>3}{'cond':>11}{'worst case':>13}{'typical':>11}")
for n in (2, 4, 6, 8, 10):
    A = hilbert(n)
    U, S, Vh = np.linalg.svd(A)
    x = Vh[0]
    b = A @ x
    db = 1e-12 * U[:, -1]
    moved = np.linalg.solve(A, b + db) - x
    worst = (np.linalg.norm(moved) / np.linalg.norm(x)) / (np.linalg.norm(db) / np.linalg.norm(b))
    rates = []
    for _ in range(200):
        dr = rng.normal(size=n)
        dr = 1e-12 * dr / np.linalg.norm(dr)
        m = np.linalg.solve(A, b + dr) - x
        rates.append((np.linalg.norm(m) / np.linalg.norm(x)) / (1e-12 / np.linalg.norm(b)))
    print(f"{n:>3}{S[0] / S[-1]:>11.3g}{worst:>13.3g}{np.median(rates):>11.3g}")
