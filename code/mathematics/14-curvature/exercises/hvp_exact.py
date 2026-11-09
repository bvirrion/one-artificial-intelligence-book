"""For least squares, H v = 2 X.T (X v): exact, against differences at many h."""
import numpy as np

rng = np.random.default_rng(0)
X0 = rng.normal(size=(300, 200))
y0 = rng.normal(size=300)


def grad(w):
    return 2 * X0.T @ (X0 @ w - y0)


def exact_hvp(v):
    return 2 * X0.T @ (X0 @ v)


if __name__ == "__main__":
    w = rng.normal(size=200)
    v = rng.normal(size=200)
    H = 2 * X0.T @ X0
    print("exact product, gap to H v:", np.abs(exact_hvp(v) - H @ v).max())
    for h in (1e-1, 1e-4, 1e-8, 1e-12):
        gap = np.abs((grad(w + h * v) - grad(w - h * v)) / (2 * h) - H @ v).max()
        print(f"differences, h = {h:.0e}: gap {gap:.1e}")
    print("multiplications: forming H", 2 * 300 * 200 * 200, " one product", 2 * 300 * 200)
