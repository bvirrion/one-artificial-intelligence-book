import numpy as np
from s01_histogram import bin_edges, score
from sklearn.datasets import load_breast_cancer


def histograms(B, g, h, rows, nbins):
    """G and H per bin for every column, from the given rows: one pass over those rows."""
    G = np.stack([np.bincount(B[rows, j], g[rows], nbins) for j in range(B.shape[1])])
    H = np.stack([np.bincount(B[rows, j], h[rows], nbins) for j in range(B.shape[1])])
    return G, H


def grow(B, g, h, rows, hist, depth, nbins, visits):
    if depth == 0:
        return
    G, H = hist
    GL, HL = np.cumsum(G, axis=1)[:, :-1], np.cumsum(H, axis=1)[:, :-1]
    Gt, Ht = G.sum(1, keepdims=True), H.sum(1, keepdims=True)
    HR = Ht - HL
    gains = score(GL, HL) + score(Gt - GL, HR) - score(Gt, Ht)
    gains[(HL == 0) | (HR == 0)] = -np.inf  # both children must hold rows
    j, k = np.unravel_index(np.argmax(gains), gains.shape)
    if gains[j, k] <= 0:
        return
    left, right = rows[B[rows, j] <= k], rows[B[rows, j] > k]
    small, large = (left, right) if len(left) <= len(right) else (right, left)
    small_hist = histograms(B, g, h, small, nbins)  # built from rows
    large_hist = (G - small_hist[0], H - small_hist[1])  # parent minus sibling: no rows touched
    direct = histograms(B, g, h, large, nbins)
    visits["equal"] += bool(np.allclose(large_hist[0], direct[0]) and np.allclose(large_hist[1], direct[1]))
    visits["naive"] += len(left) + len(right)
    visits["subtraction"] += len(small)
    visits["splits"] += 1
    grow(B, g, h, small, small_hist, depth - 1, nbins, visits)
    grow(B, g, h, large, large_hist, depth - 1, nbins, visits)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    B = np.stack([np.searchsorted(bin_edges(X[:, j], 63), X[:, j], side="right") for j in range(X.shape[1])], 1)
    g, h = 0.5 - y, np.full(len(y), 0.25)
    rows = np.arange(len(y))
    visits = {"naive": 0, "subtraction": 0, "equal": 0, "splits": 0}
    grow(B, g, h, rows, histograms(B, g, h, rows, 64), 4, 64, visits)
    print(f"rows visited to build the children's histograms, depth 4: naive {visits['naive']},"
          f" with subtraction {visits['subtraction']}")
    print(f"subtracted histograms equal to the ones built from rows: {visits['equal']} of {visits['splits']}")
