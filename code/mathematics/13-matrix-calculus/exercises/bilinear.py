"""x.T A y: its gradient in x and in y, against nudging."""
import numpy as np


def nudge(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(x.size):
        up, down = x.copy(), x.copy()
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g


rng = np.random.default_rng(0)
A = rng.normal(size=(3, 4))
x0 = rng.normal(size=3)
y0 = rng.normal(size=4)

if __name__ == "__main__":
    print("in x, gap to A y:  ", np.abs(nudge(lambda v: v @ A @ y0, x0) - A @ y0).max())
    print("in y, gap to A.T x:", np.abs(nudge(lambda v: x0 @ A @ v, y0) - A.T @ x0).max())
    print("shapes:", (A @ y0).shape, (A.T @ x0).shape)
    a = rng.normal(size=4)
    print("(a.x)^2, gap to 2 (a.x) a:", np.abs(nudge(lambda v: (a @ v) ** 2, y0) - 2 * (a @ y0) * a).max())
