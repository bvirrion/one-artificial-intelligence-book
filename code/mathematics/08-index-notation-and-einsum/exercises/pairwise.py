"""Exercise 7: all squared distances between two sets of points, three ways."""
import numpy as np


def by_loop(X, Y):
    return np.array([[((x - y) ** 2).sum() for y in Y] for x in X])


def by_broadcast(X, Y):
    return ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=-1)


def by_einsum(X, Y):
    return (np.einsum("ni,ni->n", X, X)[:, None] + np.einsum("mi,mi->m", Y, Y)[None, :]
            - 2 * np.einsum("ni,mi->nm", X, Y))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(6, 3)), rng.normal(size=(5, 3))
    print("shape:", by_einsum(X, Y).shape)
    print("gap broadcast against loop:", np.abs(by_broadcast(X, Y) - by_loop(X, Y)).max())
    print("gap einsum against loop:   ", np.abs(by_einsum(X, Y) - by_loop(X, Y)).max())
    print("bytes of working memory, n = m = 10 000, d = 100")
    print("  broadcast's difference array:", 10_000 * 10_000 * 100 * 8 / 1e9, "GB")
    print("  einsum's largest array:      ", 10_000 * 10_000 * 8 / 1e9, "GB")
    print("rounding: near points in large coordinates")
    Z = rng.normal(size=(4, 3)) * 1e8
    W = Z + 1e-3
    print("  true squared distance is about", 3 * 1e-3 ** 2)
    print("  broadcast, first point to its neighbour:", by_broadcast(Z, W)[0, 0])
    print("  einsum, first point to its neighbour:   ", by_einsum(Z, W)[0, 0])
    print("  einsum, entries below zero:", int((np.diag(by_einsum(Z, W)) < 0).sum()), "of 4")
