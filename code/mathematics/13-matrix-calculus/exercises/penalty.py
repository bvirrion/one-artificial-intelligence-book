"""|Xw - y|^2 + lam |w|^2: set the gradient to zero, and check three ways."""
import numpy as np


def solve(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


rng = np.random.default_rng(0)
X0 = rng.normal(size=(30, 4))
y0 = X0 @ np.array([1.0, -2.0, 0.5, 0.0]) + 0.1 * rng.normal(size=30)

if __name__ == "__main__":
    for lam in (0.0, 1.0, 100.0):
        w = solve(X0, y0, lam)
        gradient = 2 * X0.T @ (X0 @ w - y0) + 2 * lam * w
        stacked = np.vstack([X0, np.sqrt(lam) * np.eye(4)])
        target = np.concatenate([y0, np.zeros(4)])
        other = np.linalg.lstsq(stacked, target, rcond=None)[0]
        print(f"lam {lam:5.1f}: w {w.round(3)}  |w| {np.linalg.norm(w):.3f}  gradient {np.abs(gradient).max():.1e}"
              f"  gap to stacked lstsq {np.abs(w - other).max():.1e}")
