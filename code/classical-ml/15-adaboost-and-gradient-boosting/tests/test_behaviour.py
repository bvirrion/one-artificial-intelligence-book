"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


ST = load("s01_stump")
AB = load("s02_by_hand")
D = load("s03_rounds")
GB = load("s06_residuals")
LG = load("s07_logistic")
RT = load("s09_rates")


def mutant(step, old, new, name):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8").split("\n\nif __name__")[0]
    assert source.count(old) == 1, old
    space = {}
    exec(compile(source.replace(old, new), "mutant", "exec"), space)
    return space[name]


def test_stump_is_best_under_weights():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([1, 1, -1, -1, 1])
    w = np.full(5, 0.2)
    err, j, t, sign = ST.stump(X, y, w)
    assert abs(err - 0.2) < 1e-12 and t == 2.5 and sign == 1
    brute = min(np.sum(w[np.where(X[:, 0] <= c, s, -s) != y]) for c in np.arange(0.5, 6, 0.5) for s in (1, -1))
    assert abs(err - brute) < 1e-12


def test_update_leaves_last_stump_at_one_half():
    X, y = D.disc(200, 5)
    w = np.ones(len(y)) / len(y)
    rule = ST.stump(X, y, w)
    h = ST.predict_stump(rule, X)
    alpha = 0.5 * np.log((1 - rule[0]) / rule[0])
    w = w * np.exp(-alpha * y * h)
    w /= w.sum()
    assert abs(w[h != y].sum() - 0.5) < 1e-12


def test_adaboost_lowers_training_error_on_the_disc():
    X, y = D.disc(300, 0)
    rules, alphas, errors = AB.adaboost(X, y, 60)
    assert np.all(errors < 0.5) and np.all(alphas > 0)
    assert np.mean(np.sign(AB.score(rules, alphas, X)) != y) < 0.05


def test_mutant_wrong_alpha_is_caught():
    X, y = D.disc(300, 0)
    bad = mutant("s02_by_hand", "alpha = 0.5 * np.log((1 - eps) / eps)", "alpha = 0.5 * np.log(eps / (1 - eps))", "adaboost")
    rules, alphas, _ = bad(X, y, 60)
    good_rules, good_alphas, _ = AB.adaboost(X, y, 60)
    assert np.mean(np.sign(AB.score(rules, alphas, X)) != y) > 0.2
    assert np.mean(np.sign(AB.score(good_rules, good_alphas, X)) != y) < 0.05


def test_squared_boosting_lowers_training_error_every_round():
    X, y = GB.friedman(300, 0)
    f0, trees = GB.boost_squares(X, y, 30)
    errors = [np.mean((y - GB.predict(f0, trees[:t], X)) ** 2) for t in range(31)]
    assert all(b < a for a, b in zip(errors, errors[1:], strict=False))


def test_pseudo_residuals_match_finite_differences():
    y = np.array([0, 1, 1, 0, 1], dtype=float)
    F = np.array([0.3, -1.2, 2.0, 0.0, 0.5])
    step = 1e-6
    numeric = [-(LG.log_loss(y, F + step * e) - LG.log_loss(y, F - step * e)) / (2 * step) * len(y) for e in np.eye(5)]
    assert np.allclose(numeric, LG.pseudo_residuals(y, F), atol=1e-6)


def test_mutant_wrong_sign_residual_is_caught():
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True)
    _, _, good = LG.boost_logistic(X[:200], y[:200], 10)
    bad = mutant("s07_logistic", "return y - 1 / (1 + np.exp(-F))", "return 1 / (1 + np.exp(-F)) - y", "boost_logistic")
    _, _, worse = bad(X[:200], y[:200], 10)
    assert good[-1] < good[0] and worse[-1] > worse[0]


def test_rate_two_neither_learns_nor_diverges_on_training_rows():
    X, y = GB.friedman(300, 0)
    _, trees = GB.boost_squares(X, y, 1, rate=2.0)
    one = GB.predict(y.mean(), trees, X, rate=2.0)
    assert abs(np.mean((y - one) ** 2) - np.var(y)) < 1e-9


def test_rate_curve_has_one_value_per_round():
    Xa, ya = GB.friedman(300, 0)
    Xb, yb = GB.friedman(300, 1)
    curve = RT.test_curve(Xa, ya, Xb, yb, 0.1, 20)
    assert curve.shape == (20,) and curve[-1] < curve[0]
