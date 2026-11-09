"""Figure data for chapter 19: Lloyd's iterations, the failure gallery, scores against k, a dendrogram."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_lloyd import assign, blobs, lloyd  # noqa: E402
from s06_gallery import gallery, kmeans  # noqa: E402
from s08_silhouette import silhouette  # noqa: E402
from s10_agglomerative import agglomerate  # noqa: E402


def iterations():
    X, _ = blobs()
    start = X[np.random.default_rng(1).choice(len(X), 3, replace=False)]  # the start of s01
    after_one = np.array([X[assign(X, start)[0] == k].mean(0) for k in range(3)])
    final, labels, _ = lloyd(X, start)
    cols = [X[:, 0], X[:, 1], assign(X, start)[0], assign(X, after_one)[0], labels]
    np.savetxt(OUT / "lloyd_points.csv", np.c_[tuple(cols)], delimiter=",", header="x,y,l0,l1,l2",
               comments="", fmt=["%.3f", "%.3f", "%d", "%d", "%d"])
    rows = [(p, *c) for p, cs in enumerate([start, after_one, final]) for c in cs]
    np.savetxt(OUT / "lloyd_centres.csv", rows, delimiter=",", header="panel,x,y", comments="",
               fmt=["%d", "%.3f", "%.3f"])


def failures():
    for i, (name, (X, _, k)) in enumerate(gallery().items()):
        labels = kmeans(X, k)[1]
        x = X[:, 0] / 1000 if name == "mixed units" else X[:, 0]  # plotted back in kilometres
        np.savetxt(OUT / f"gallery{i}.csv", np.c_[x, X[:, 1], labels], delimiter=",", header="x,y,label",
                   comments="", fmt=["%.3f", "%.3f", "%d"])


def scores():
    X, _ = blobs()
    noise = np.random.default_rng(0).uniform(0, 7, (300, 2))  # the table of s09
    rows = []
    for k in range(1, 9):
        row = [k]
        for data in (X, noise):
            centres, labels, history = kmeans(data, k)
            row += [history[-1], silhouette(data, labels) if k > 1 else np.nan]
        rows.append(row)
    np.savetxt(OUT / "scores.csv", rows, delimiter=",", header="k,inertia_blobs,sil_blobs,inertia_noise,sil_noise",
               comments="", fmt=["%d", "%.1f", "%.4f", "%.1f", "%.4f"])


def dendrogram():
    """Complete linkage on 24 of the blob points; U-shaped segments separated by nan rows."""
    X, truth = blobs()
    pick = np.r_[0:8, 100:108, 200:208]
    merges = agglomerate(X[pick], "complete")
    n = len(pick)
    order, children = [], {n + i: (a, b) for i, (a, b, _, _) in enumerate(merges)}

    def leaves(c):
        if c < n:
            order.append(c)
        else:
            leaves(children[c][0])
            leaves(children[c][1])
    leaves(2 * n - 2)
    x = {c: float(i) for i, c in enumerate(order)}
    height = {c: 0.0 for c in range(n)}
    segments = []
    for i, (a, b, h, _) in enumerate(merges):
        x[n + i], height[n + i] = (x[a] + x[b]) / 2, h
        segments += [(x[a], height[a]), (x[a], h), (x[b], h), (x[b], height[b]), (np.nan, np.nan)]
    np.savetxt(OUT / "dendrogram.csv", segments, delimiter=",", header="x,y", comments="", fmt="%.4f")
    np.savetxt(OUT / "dendrogram_leaves.csv", [(x[c], truth[pick][c]) for c in order], delimiter=",",
               header="x,group", comments="", fmt=["%.0f", "%d"])


if __name__ == "__main__":
    iterations()
    failures()
    scores()
    dendrogram()
