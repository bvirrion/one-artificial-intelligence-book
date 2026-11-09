import numpy as np
from s01_curve import digits, fit
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph


def propagate(X, lab, y_lab, k=10):
    """Harmonic label propagation on a 10-nearest-neighbour graph: each unlabelled score is the average of its
    neighbours' scores, the labelled ones held at 0 or 1. Returns 0-1 labels for every row."""
    W = kneighbors_graph(X, k)
    L = csgraph.laplacian(((W + W.T) > 0).astype(float)).tocsr()
    unl = np.setdiff1d(np.arange(len(X)), lab)
    f = spsolve(L[unl][:, unl].tocsc(), -L[unl][:, lab] @ y_lab.astype(float))
    out = np.zeros(len(X), int)
    out[lab], out[unl] = y_lab, f > 0.5
    return out


if __name__ == "__main__":
    (Xp, digit_p), (Xt, digit_t) = digits()
    ink_cut = np.median(Xp.sum(1))
    tasks = {"digit 0 to 4": lambda X, d: (d < 5).astype(int),
             "ink above median": lambda X, d: (X.sum(1) > ink_cut).astype(int)}
    for name, label in tasks.items():
        yp, yt = label(Xp, digit_p), label(Xt, digit_t)
        res = {n: [] for n in ("logistic", "1-NN", 100, 300, 1480)}
        for seed in range(10):
            rng = np.random.default_rng(seed)
            lab = np.r_[[rng.choice(np.flatnonzero(yp == c), 10, replace=False) for c in (0, 1)]].ravel()
            rest = rng.permutation(np.setdiff1d(np.arange(len(yp)), lab))
            res["logistic"].append(fit(Xp[lab], yp[lab]).score(Xt, yt))
            res["1-NN"].append(KNeighborsClassifier(1).fit(Xp[lab], yp[lab]).score(Xt, yt))
            for n in (100, 300, 1480):
                rows = np.r_[lab, rest[:n]]
                guess = propagate(Xp[rows], np.arange(20), yp[lab])
                res[n].append(KNeighborsClassifier(1).fit(Xp[rows], guess).score(Xt, yt))
        print(f"{name}, 20 labels; test accuracy over 10 draws")
        print("   supervised: logistic " + f"{np.mean(res['logistic']):.3f}, 1-NN {np.mean(res['1-NN']):.3f}")
        print("   propagated, then 1-NN: " + ", ".join(
              f"{n} unlabelled {np.mean(res[n]):.3f}" for n in (100, 300, 1480)))
