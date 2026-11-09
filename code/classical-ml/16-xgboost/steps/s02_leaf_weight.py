import numpy as np
from s01_grad_hess import grad_hess

# Eight rows, one column; the model so far predicts margin 0, probability one half, for all.
x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
y = np.array([0, 0, 1, 0, 1, 1, 1, 1], dtype=float)


def leaf_weight(g, h, lam):
    """The weight that minimises sum(g w + h w^2 / 2) + lam w^2 / 2 over one leaf."""
    return -g.sum() / (h.sum() + lam)


if __name__ == "__main__":
    g, h = grad_hess(y, np.zeros(len(y)))
    print("g", g.tolist())
    print("h", h.tolist())
    print(f"G = {g.sum()}, H = {h.sum()}")
    for lam in (0.0, 1.0, 10.0):
        print(f"lambda {lam:4}: one leaf for all eight rows, w = {leaf_weight(g, h, lam):.4f}")
