"""Exercise 3: the harmonic solution on a path of five nodes, ends labelled 0 and 1, and with a shortcut."""
import numpy as np


def harmonic(W, lab, y_lab):
    L = np.diag(W.sum(1)) - W
    unl = [i for i in range(len(W)) if i not in lab]
    f = np.linalg.solve(L[np.ix_(unl, unl)], -L[np.ix_(unl, lab)] @ np.asarray(y_lab, float))
    return [round(float(v), 4) for v in f]


def path(n=5):
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1
    return W


if __name__ == "__main__":
    W = path()
    print(harmonic(W, [0, 4], [0, 1]))
    W[1, 4] = W[4, 1] = 1  # an edge from node 1 to the node labelled 1
    print(harmonic(W, [0, 4], [0, 1]))
