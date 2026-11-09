"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_wine

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


IMP = load("s01_impurity")
S = load("s02_split")
G = load("s03_grow")
P = load("s04_predict")
R = load("s09_regression")
K = load("s11_prune")
C = load("s14_cost")


def test_impurities_at_known_points():
    assert IMP.entropy([5, 5]) == 1.0 and IMP.gini([5, 5]) == 0.5
    assert IMP.entropy([10, 0]) == 0.0 and IMP.gini([10, 0]) == 0.0
    assert abs(IMP.entropy([1, 1, 1, 1]) - 2) < 1e-12


def brute_split(X, y, classes):
    best = (0.0, None, None)
    parent = IMP.gini([np.sum(y == c) for c in classes])
    for j in range(X.shape[1]):
        v = np.unique(X[:, j])
        for t in (v[1:] + v[:-1]) / 2:
            go = X[:, j] <= t
            after = sum(np.mean(m) * IMP.gini([np.sum(y[m] == c) for c in classes]) for m in (go, ~go))
            if parent - after > best[0] + 1e-12:
                best = (parent - after, j, t)
    return best


def test_sorted_sweep_equals_brute_force():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 6, (60, 3)).astype(float)  # many ties, the case a sweep gets wrong
    y = rng.integers(0, 3, 60)
    fast, slow = S.best_split(X, y, np.unique(y)), brute_split(X, y, np.unique(y))
    assert fast[1:] == slow[1:] and abs(fast[0] - slow[0]) < 1e-12


def test_mutant_sweep_without_tie_mask_cuts_inside_equal_values():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 6, (60, 3)).astype(float)
    y = rng.integers(0, 3, 60)
    source = (STEPS / "s02_split.py").read_text(encoding="utf8")
    mutant = source.replace("impurity[xs[1:] == xs[:-1]] = np.inf", "pass")
    space = {}
    exec(compile(mutant, "mutant", "exec"), space)
    gain, j, t = space["best_split"](X, y, np.unique(y))
    honest = brute_split(X, y, np.unique(y))
    assert gain > honest[0] + 1e-9  # it claims a gain no threshold can give: a cut between two equal values


def test_full_tree_is_pure_and_predicts_training_rows():
    X, y = load_wine(return_X_y=True)
    tree = G.grow(X, y, np.unique(y))
    assert np.all(P.predict(tree, X, np.unique(y)) == y)


def test_identical_rows_stop_without_recursion():
    X = np.ones((4, 2))
    tree = G.grow(X, np.array([0, 1, 0, 1]), np.array([0, 1]))
    assert "feature" not in tree and tree["counts"].tolist() == [2, 2]


def test_variance_cut_matches_brute_force():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 1, 50), rng.normal(size=50)
    t, gain = R.best_cut(x, y)
    sse = lambda m: np.sum((y[m] - y[m].mean()) ** 2) if m.any() else 0.0  # noqa: E731
    cuts = (np.sort(x)[1:] + np.sort(x)[:-1]) / 2
    brute = max(cuts, key=lambda c: -(sse(x <= c) + sse(x > c)))
    assert np.isclose(t, brute) and np.isclose(gain, np.sum((y - y.mean()) ** 2) - sse(x <= t) - sse(x > t))


def test_pruning_path_is_nested_and_prices_increase():
    X, y = load_wine(return_X_y=True)
    path = K.prune_path(G.grow(X, y, np.unique(y)), len(y))
    sizes = [P.leaves(tree) for _, tree in path]
    prices = [alpha for alpha, _ in path]
    assert sizes == sorted(sizes, reverse=True) and sizes[-1] == 1
    assert prices == sorted(prices)


def test_mutant_pruning_that_ignores_leaf_count_is_caught():
    tree = G.grow(K.Xa, K.ya, K.classes)  # the step's noisy table
    source = (STEPS / "s11_prune.py").read_text(encoding="utf8").split("\n\nX, y =")[0]
    mutant = source.replace(") / (leaves(node) - 1)", ")")
    space = {"__name__": "mutant"}
    exec(compile(mutant, "mutant", "exec"), space)
    good = [P.leaves(t) for _, t in K.prune_path(tree, len(K.ya))]
    bad = [P.leaves(t) for _, t in space["prune_path"](tree, len(K.ya))]
    assert good != bad


def test_naive_and_sorted_search_agree():
    X, y = load_wine(return_X_y=True)
    y = (y == 1).astype(int)
    (g1, j1, t1), naive = C.naive_split(X[:80], y[:80])
    (g2, j2, t2), fast = C.sorted_split(X[:80], y[:80])
    assert j1 == j2 and np.isclose(t1, t2) and naive > fast


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_max_depth_bounds_leaves(depth):
    X, y = load_wine(return_X_y=True)
    assert P.leaves(G.grow(X, y, np.unique(y), max_depth=depth)) <= 2**depth
