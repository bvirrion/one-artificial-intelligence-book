"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


BI = load("s02_binner_fixed")
TR = load("s03_tree")
BO = load("s05_booster")
AC = load("s06_acceptance")
SH = load("s10_shapley")


def mutant(step, old, new, name):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space[name]


def small(n=1500, seed=0):
    X, y = BI.table(n, seed)
    return X[: n * 2 // 3], X[n * 2 // 3:], y[: n * 2 // 3], y[n * 2 // 3:]


def test_first_draft_binner_overflows_and_fixed_one_fits():
    spec = importlib.util.spec_from_file_location("s01", STEPS / "s01_binner.py")
    module = importlib.util.module_from_spec(spec)
    source = (STEPS / "s01_binner.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    exec(compile(source, "s01", "exec"), module.__dict__)
    X, _ = BI.table(500, 0)
    with pytest.raises(OverflowError):
        module.Binner().fit(X).transform(X)
    B = BI.Binner().fit(X).transform(X)
    assert B[np.isnan(X[:, 2]), 2].min() == 255 and B[~np.isnan(X[:, 2]), 2].max() <= 254


def test_tree_leaf_is_newton_step():
    X, y = BI.table(400, 1)
    B = BI.Binner(16).fit(X).transform(X)
    g, h = 0.5 - y, np.full(len(y), 0.25)
    stump = TR.Tree(max_depth=0, nbins=16).fit(B, g, h)
    assert np.allclose(stump.predict(B), -g.sum() / (h.sum() + 1.0))


def test_split_gain_matches_exhaustive_search():
    rng = np.random.default_rng(0)
    B = rng.integers(0, 7, size=(300, 2)).astype(np.uint8)
    g, h = rng.normal(size=300), np.full(300, 0.25)
    G, H = TR.histograms(B, g, h, np.arange(300), 8)
    gain, j, b, _ = TR.best_split(G, H, 1.0, 0.0, np.ones(2, bool))
    best = max((sum(g[m]) ** 2 / (h[m].sum() + 1) + sum(g[~m]) ** 2 / (h[~m].sum() + 1) - g.sum() ** 2 / (h.sum() + 1),
                jj, bb) for jj in range(2) for bb in range(6) for m in [B[:, jj] <= bb])
    assert abs(gain - best[0]) < 1e-9 and (j, b) == best[1:]


def test_booster_passes_acceptance_on_a_small_table():
    Xa, Xb, ya, yb = small()
    m_ours, _ = AC.ours(Xa, ya, Xb, rounds=30, eta=0.3, max_depth=3, lam=1.0)
    m_lib, _ = AC.library(Xa, ya, Xb, rounds=30, eta=0.3, max_depth=3, lam=1.0)
    gap, corr, passed = AC.acceptance(yb, m_ours, m_lib, tolerance=0.01)
    assert passed and corr > 0.95


def test_training_loss_falls_every_round():
    Xa, _, ya, _ = small()
    _, losses = BO.boost(BI.Binner().fit(Xa).transform(Xa), ya, rounds=20)
    assert all(b < a for a, b in zip(losses, losses[1:], strict=False))


def test_mutant_without_lambda_in_the_leaf_is_caught():
    Tree = mutant("s03_tree", "leaf = -G[0].sum() / (H[0].sum() + self.lam)", "leaf = -G[0].sum() / H[0].sum()",
                  "Tree")
    X, y = BI.table(400, 1)
    B = BI.Binner(16).fit(X).transform(X)
    g, h = 0.5 - y, np.full(len(y), 0.25)
    assert not np.allclose(Tree(max_depth=0, nbins=16).fit(B, g, h).predict(B), -g.sum() / (h.sum() + 1.0))


def test_mutant_without_hessian_fails_acceptance():
    X, y = BI.table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    binner = BI.Binner().fit(Xa)
    trees, _ = BO.boost(binner.transform(Xa), ya, hessian=np.ones_like)
    m_lib, _ = AC.library(Xa, ya, Xb, **AC.SETTINGS)
    assert not AC.acceptance(yb, BO.predict_margin(trees, binner.transform(Xb)), m_lib)[2]


def test_shapley_sums_to_margin_and_unused_feature_is_zero():
    booster, tree, X4 = SH.one_tree()
    for x in X4[:20]:
        phi = SH.shapley(tree, x)
        assert abs(SH.value(tree, x, set()) + phi.sum() - SH.value(tree, x, {0, 1, 2, 3})) < 1e-9
    used = {int(n["split"][1:]) for n in walk(tree)}
    for j in set(range(4)) - used:
        assert all(abs(SH.shapley(tree, x)[j]) < 1e-12 for x in X4[:5])


def walk(node):
    if "leaf" in node:
        return []
    return [node] + [n for kid in node["children"] for n in walk(kid)]


def test_mutant_with_unweighted_value_is_caught():
    value = mutant("s10_shapley",
                   'return (left["cover"] * value(left, x, known) + right["cover"] * value(right, x, known)) / node["cover"]',
                   "return (value(left, x, known) + value(right, x, known)) / 2", "value")
    booster, tree, X4 = SH.one_tree()
    import xgboost as xgb
    library_bias = booster.predict(xgb.DMatrix(X4[:1], nthread=1), pred_contribs=True)[0, -1]
    assert abs(SH.value(tree, X4[0], set()) - library_bias) < 1e-5
    assert abs(value(tree, X4[0], set()) - library_bias) > 1e-3
