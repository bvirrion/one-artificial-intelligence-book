"""How big a step? Find the largest stable factor by bisection, on quadratics and on one function that is not."""
import numpy as np


def bowl(eigenvalues, seed=0):
    d = len(eigenvalues)
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return Q @ np.diag(eigenvalues) @ Q.T, Q


def stable(H, factor, x0, steps=20000):
    x = x0.copy()
    start = np.linalg.norm(x)
    for _ in range(steps):
        x = x - factor * H @ x
        size = np.linalg.norm(x)
        if size > 1e6 * start:
            return False
        if size < 1e-12 * start:
            return True
    return np.linalg.norm(x) < start


def threshold(H, x0, low=0.001, high=10.0, rounds=40):
    for _ in range(rounds):
        middle = (low + high) / 2
        if stable(H, middle, x0):
            low = middle
        else:
            high = middle
    return low


def quartic_stable(factor, x, steps=2000):
    for _ in range(steps):
        x = x - factor * 4 * x ** 3
        if abs(x) > 1e6:
            return False
    return True


def quartic_threshold(x0, low=1e-5, high=10.0, rounds=50):
    for _ in range(rounds):
        middle = (low + high) / 2
        if quartic_stable(middle, x0):
            low = middle
        else:
            high = middle
    return low


if __name__ == "__main__":
    print("one dimension, curvature c: bisection against 2/c")
    for c in (1.0, 5.0, 20.0):
        print(f"  c = {c:>4}: {threshold(np.array([[c]]), np.array([1.0])):.6f}  2/c = {2 / c:.6f}")
    H, Q = bowl([1.0, 5.0, 20.0])
    print("three dimensions, eigenvalues 1, 5, 20")
    print("  largest eigenvalue from eigvalsh:", np.linalg.eigvalsh(H)[-1].round(6))
    print(f"  random start: {threshold(H, np.random.default_rng(1).normal(size=3)):.6f}  2/20 = {2 / 20:.6f}")
    for i, c in enumerate((1.0, 5.0, 20.0)):
        print(f"  start along the eigenvector of {c:>4}: {threshold(H, Q[:, i]):.6f}")
    Hexact = np.diag([1.0, 5.0, 20.0])
    on_axis = threshold(Hexact, np.array([1.0, 0.0, 0.0]))
    print("  exact diagonal H, start exactly on the first axis:", round(on_axis, 6))
    print("x^4, a curvature that depends on where you are: 12 x^2")
    for x0 in (0.5, 1.0, 2.0, 4.0):
        limit = quartic_threshold(x0)
        print(f"  start {x0}: largest factor {limit:.6f}  2/curvature at the start {2 / (12 * x0 ** 2):.6f}"
              f"  ratio {limit * 12 * x0 ** 2 / 2:.3f}")
