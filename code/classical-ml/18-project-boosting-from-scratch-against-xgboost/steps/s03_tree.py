import numpy as np
from s02_binner_fixed import Binner, table


def histograms(B, g, h, rows, nbins):
    """G and H for every column and bin at once: one bincount over the node's rows."""
    d = B.shape[1]
    flat = (B[rows].astype(np.int64) + np.arange(d) * nbins).ravel()
    G = np.bincount(flat, np.repeat(g[rows], d), d * nbins).reshape(d, nbins)
    H = np.bincount(flat, np.repeat(h[rows], d), d * nbins).reshape(d, nbins)
    return G, H


def best_split(G, H, lam, min_child_weight, allowed):
    """The best (gain, column, bin, missing to the left) over the allowed columns; the last bin is missing."""
    GL, HL = np.cumsum(G[:, :-1], 1), np.cumsum(H[:, :-1], 1)
    Gt, Ht = G.sum(1, keepdims=True), H.sum(1, keepdims=True)
    best = (0.0, None, None, False)
    for missing_left in (False, True):
        gl, hl = GL + missing_left * G[:, -1:], HL + missing_left * H[:, -1:]
        with np.errstate(divide="ignore", invalid="ignore"):  # empty children with lambda 0; masked below
            gain = gl**2 / (hl + lam) + (Gt - gl) ** 2 / (Ht - hl + lam) - Gt**2 / (Ht + lam)
        gain[(hl < min_child_weight) | (Ht - hl < min_child_weight)] = -np.inf
        gain[~allowed] = -np.inf
        j, b = np.unravel_index(np.argmax(gain), gain.shape)
        if gain[j, b] > best[0]:
            best = (float(gain[j, b]), int(j), int(b), missing_left)
    return best


def goes_left(column, b, missing_left, nbins):
    return np.where(column == nbins - 1, missing_left, column <= b)


class Tree:
    """A depth-wise tree on binned columns, with Newton leaves -G / (H + lambda)."""

    def __init__(self, max_depth=3, lam=1.0, min_child_weight=1.0, nbins=256, max_features=None, rng=None):
        self.max_depth, self.lam, self.mcw, self.nbins = max_depth, lam, min_child_weight, nbins
        self.max_features, self.rng = max_features, rng

    def fit(self, B, g, h, rows=None):
        self.root = self.grow(B, g, h, np.arange(len(g)) if rows is None else rows, 0)
        return self

    def grow(self, B, g, h, rows, depth):
        G, H = histograms(B, g, h, rows, self.nbins)
        leaf = -G[0].sum() / (H[0].sum() + self.lam)
        allowed = np.ones(B.shape[1], dtype=bool)
        if self.max_features:  # a random subset of columns at each node, as in a random forest
            allowed[:] = False
            allowed[self.rng.choice(B.shape[1], self.max_features, replace=False)] = True
        gain, j, b, missing_left = best_split(G, H, self.lam, self.mcw, allowed)
        if depth == self.max_depth or j is None:
            return leaf
        left = goes_left(B[rows, j], b, missing_left, self.nbins)
        return (j, b, missing_left, self.grow(B, g, h, rows[left], depth + 1),
                self.grow(B, g, h, rows[~left], depth + 1))

    def predict(self, B, node=None, rows=None):
        node, rows = (self.root, np.arange(len(B))) if node is None else (node, rows)
        out = np.empty(len(rows))
        if not isinstance(node, tuple):
            out[:] = node
            return out
        j, b, missing_left, left, right = node
        mask = goes_left(B[rows, j], b, missing_left, self.nbins)
        out[mask], out[~mask] = self.predict(B, left, rows[mask]), self.predict(B, right, rows[~mask])
        return out


if __name__ == "__main__":
    X, y = table()
    B = Binner().fit(X).transform(X)
    g, h = 0.5 - y, np.full(len(y), 0.25)  # the first round of a log-loss booster, from probability one half
    tree = Tree(max_depth=2).fit(B, g, h)
    print("root split (column, bin, missing to the left):", tree.root[:3])
    print("leaves:", np.round(np.unique(tree.predict(B)), 4))
