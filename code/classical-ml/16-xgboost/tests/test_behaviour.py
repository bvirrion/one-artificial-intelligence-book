"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


GH = load("s01_grad_hess")
LW = load("s02_leaf_weight")
GA = load("s03_gain")
TR = load("s04_one_tree")
MI = load("s10_informative_missing")


def mutant(step, old, new, name):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {"__name__": "mutant"}
    sys.path.insert(0, str(STEPS))
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space[name]


def small_table():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.5, 200) > 0).astype(float)
    return X, y


def library_tree(X, y, **extra):
    params = {"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5, "max_depth": 2,
              "eta": 0.3, "lambda": 1.0, "min_child_weight": 1.0, "nthread": 1} | extra
    return json.loads(xgb.train(params, xgb.DMatrix(X, label=y, nthread=1), 1).get_dump(dump_format="json")[0])


def leaves_of(node, key="leaf"):
    return [node[key]] if key in node else [v for kid in node["children"] for v in leaves_of(kid, key)]


def test_grad_hess_match_finite_differences():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    m = np.array([-1.0, 0.2, 2.0, 0.7])
    g, h = GH.grad_hess(y, m)
    e = 1e-4
    assert np.allclose(g, (GH.log_loss(y, m + e) - GH.log_loss(y, m - e)) / (2 * e), atol=1e-6)
    assert np.allclose(h, (GH.log_loss(y, m + e) - 2 * GH.log_loss(y, m) + GH.log_loss(y, m - e)) / e**2, atol=1e-5)


def test_leaf_weight_and_gain_on_eight_rows():
    g, h = GH.grad_hess(LW.y, np.zeros(8))
    assert abs(LW.leaf_weight(g, h, 1.0) - 1 / 3) < 1e-12
    assert abs(GA.gain(g, h, LW.x < 4.5, 1.0) - 13 / 6) < 1e-12


def test_our_tree_matches_the_library():
    X, y = small_table()
    g, h = GH.grad_hess(y, np.zeros(len(y)))
    ours = TR.grow(X, g, h)
    assert np.allclose(leaves_of(ours), leaves_of(library_tree(X, y)), atol=1e-6)


def test_mutant_without_lambda_in_the_leaf_is_caught():
    X, y = small_table()
    g, h = GH.grad_hess(y, np.zeros(len(y)))
    bad = mutant("s04_one_tree", 'eta * -g.sum() / (h.sum() + lam)', 'eta * -g.sum() / h.sum()', "grow")
    assert not np.allclose(leaves_of(bad(X, g, h)), leaves_of(library_tree(X, y)), atol=1e-6)


def test_mutant_counting_rows_for_min_child_weight_is_caught():
    X, y = small_table()
    g, h = GH.grad_hess(y, np.zeros(len(y)))
    old = "(HL[:-1] >= min_child_weight) & (H - HL[:-1] >= min_child_weight)"
    new = "(np.arange(1, len(xs)) >= min_child_weight) & (len(xs) - np.arange(1, len(xs)) >= min_child_weight)"
    bad = mutant("s04_one_tree", old, new, "grow")
    library = leaves_of(library_tree(X, y, min_child_weight=10.0, max_depth=4))
    assert np.allclose(sorted(leaves_of(TR.grow(X, g, h, min_child_weight=10.0, max_depth=4))), sorted(library), atol=1e-6)
    assert len(leaves_of(bad(X, g, h, min_child_weight=10.0, max_depth=4))) != len(library)


def test_missing_rows_follow_the_learned_direction():
    X, y = small_table()
    X[np.random.default_rng(1).random(200) < 0.3, 0] = np.nan
    tree = library_tree(X[:, :1], y, max_depth=1)
    margin_missing = xgb.train({"objective": "binary:logistic", "tree_method": "exact", "base_score": 0.5,
                                "max_depth": 1, "nthread": 1}, xgb.DMatrix(X[:, :1], label=y, nthread=1), 1)
    out = margin_missing.predict(xgb.DMatrix(np.array([[np.nan]]), nthread=1), output_margin=True)[0]
    side = tree["children"][0] if tree["missing"] == tree["yes"] else tree["children"][1]
    assert abs(out - side["leaf"]) < 1e-6


def test_informative_missing_table_is_planted():
    X, y = MI.table(4000, 0)
    gone = np.isnan(X[:, 0])
    assert y[gone].mean() > 0.85 and 0.2 < gone.mean() < 0.35
