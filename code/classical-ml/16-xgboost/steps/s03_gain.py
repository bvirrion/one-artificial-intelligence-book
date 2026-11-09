import numpy as np
from s01_grad_hess import grad_hess
from s02_leaf_weight import x, y


def score(G, H, lam):
    return G * G / (H + lam)


def gain(g, h, left, lam):
    """Loss reduction of a split, as in the paper's equation (7) without the factor 1/2 and gamma."""
    return (score(g[left].sum(), h[left].sum(), lam) + score(g[~left].sum(), h[~left].sum(), lam)
            - score(g.sum(), h.sum(), lam))


if __name__ == "__main__":
    g, h = grad_hess(y, np.zeros(len(y)))
    print("cut at   left rows   G_L    H_L    G_R    H_R    gain")
    for cut in (x[:-1] + x[1:]) / 2:
        left = x < cut
        print(f"{cut:6.1f} {left.sum():8d} {g[left].sum():8.1f} {h[left].sum():6.2f}"
              f" {g[~left].sum():6.1f} {h[~left].sum():6.2f} {gain(g, h, left, 1.0):8.4f}")
