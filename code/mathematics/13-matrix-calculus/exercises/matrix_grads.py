"""Gradients in a matrix: |W|_F^2 and tr(C W), against nudging on the flattened entries."""
import numpy as np


def nudge(f, W, h=1e-5):
    g = np.zeros_like(W)
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            up, down = W.copy(), W.copy()
            up[i, j] += h
            down[i, j] -= h
            g[i, j] = (f(up) - f(down)) / (2 * h)
    return g


rng = np.random.default_rng(0)
W0 = rng.normal(size=(3, 2))
C0 = rng.normal(size=(2, 3))

if __name__ == "__main__":
    print("|W|_F^2, gap to 2 W:  ", np.abs(nudge(lambda W: (W * W).sum(), W0) - 2 * W0).max())
    print("tr(C W), gap to C.T:  ", np.abs(nudge(lambda W: np.trace(C0 @ W), W0) - C0.T).max())
    print("shape of W:", W0.shape, " of C:", C0.shape, " of C.T:", C0.T.shape)
