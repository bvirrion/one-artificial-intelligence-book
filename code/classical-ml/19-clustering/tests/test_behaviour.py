"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, silhouette_score

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


LL = load("s01_lloyd")
PP = load("s04_kmeanspp")
SI = load("s08_silhouette")
AG = load("s10_agglomerative")


def mutant(step, old, new, name):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space[name]


def never_rises(lloyd, runs=40):
    rng = np.random.default_rng(1)
    for _ in range(runs):
        X = rng.normal(size=(60, 2))
        history = lloyd(X, X[rng.choice(60, 4, replace=False)])[2]
        if any(b > a + 1e-9 for a, b in zip(history, history[1:], strict=False)):
            return False
    return True


def test_inertia_never_rises_and_a_median_update_breaks_it():
    assert never_rises(LL.lloyd)
    wrong = mutant("s01_lloyd", "X[labels == k].mean(0)", "np.median(X[labels == k], 0) * 1.5", "lloyd")
    assert not never_rises(wrong)


def test_assign_matches_brute_force():
    X, _ = LL.blobs()
    centres = X[:3]
    labels, inertia = LL.assign(X, centres)
    d = np.array([[((x - c) ** 2).sum() for c in centres] for x in X])
    assert np.array_equal(labels, d.argmin(1)) and abs(inertia - d.min(1).sum()) < 1e-9


def test_kmeanspp_spreads_the_starts_and_uniform_mutant_does_not():
    X = np.r_[np.zeros((50, 2)), np.full((1, 2), 100.0)]  # one far point: D^2 picks it second almost surely
    hits = sum((PP.kmeans_pp(X, 2, np.random.default_rng(s)) == 100).all(1).any() for s in range(50))
    assert hits >= 49
    uniform = mutant("s04_kmeanspp", "p=d2 / d2.sum()", "p=None", "kmeans_pp")
    hits = sum((uniform(X, 2, np.random.default_rng(s)) == 100).all(1).any() for s in range(50))
    assert hits <= 10


def test_silhouette_matches_library_and_a_mutant_without_leave_one_out_differs():
    X, _ = LL.blobs(90, 3)
    labels = np.repeat([0, 1, 2], 30)
    assert abs(SI.silhouette(X, labels) - silhouette_score(X, labels)) < 1e-9
    wrong = mutant("s08_silhouette", "a = d[i, own].sum() / (own.sum() - 1)", "a = d[i, own].mean()", "silhouette")
    assert abs(wrong(X, labels) - silhouette_score(X, labels)) > 1e-3


@pytest.mark.parametrize("linkage", ["single", "complete"])
def test_agglomerative_matches_library(linkage):
    from sklearn.cluster import AgglomerativeClustering
    X, _ = LL.blobs(60, 5)
    mine = AG.cut(AG.agglomerate(X, linkage), len(X), 3)
    theirs = AgglomerativeClustering(3, linkage=linkage).fit_predict(X)
    assert adjusted_rand_score(mine, theirs) == 1.0


def test_complete_linkage_mutant_is_caught():
    X, _ = LL.blobs()  # the chapter's table, where single linkage leaves two strays
    wrong = mutant("s10_agglomerative", 'combine = np.minimum if linkage == "single" else np.maximum',
                   "combine = np.minimum", "agglomerate")
    right = AG.cut(AG.agglomerate(X, "complete"), len(X), 3)
    assert adjusted_rand_score(right, AG.cut(wrong(X, "complete"), len(X), 3)) < 1.0


def test_cut_gives_k_clusters_and_merge_heights_never_fall_for_single():
    X, _ = LL.blobs(60, 2)
    merges = AG.agglomerate(X, "single")
    heights = [m[2] for m in merges]
    assert all(b >= a - 1e-12 for a, b in zip(heights, heights[1:], strict=False))
    for k in (1, 2, 5):
        assert len(np.unique(AG.cut(merges, len(X), k))) == k
