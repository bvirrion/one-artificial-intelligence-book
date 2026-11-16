"""What ch. 20 relies on, checked in CI on small inputs: the vectorised half step
against chapter 14's row-by-row solve; concentration, Gini and overlap on lists whose
answers are known; the logging softmax and the shortlist; and IPS and SNIPS on a
logged bandit whose value is known."""
import ast
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


def test_half_step_matches_the_row_by_row_solve():
    space = functions("loopshop", {"half_step"}, {"np": np})
    rng = np.random.default_rng(0)
    C = sp.random(30, 12, density=0.2, random_state=1, format="csr") * 10
    Y = rng.normal(size=(12, 4))
    fast = space["half_step"](Y, C, 5.0)
    for r in range(30):
        lo, hi = C.indptr[r], C.indptr[r + 1]
        idx, c = C.indices[lo:hi], C.data[lo:hi]
        A = Y.T @ Y + (Y[idx].T * c) @ Y[idx] + 5.0 * np.eye(4)
        assert np.allclose(fast[r], np.linalg.solve(A, (1 + c) @ Y[idx]))


def test_concentration_gini_and_overlap():
    space = functions("s02_concentration", {"top_share", "gini"}, {"np": np})
    even = np.ones(100)
    assert np.isclose(space["top_share"](even), 0.1) and np.isclose(space["gini"](even), 0)
    one = np.zeros(100)
    one[7] = 5
    assert np.isclose(space["top_share"](one), 1) and np.isclose(space["gini"](one), 0.99)
    space = functions("s04_homogeneous", {"overlap"}, {"np": np})
    same = np.tile(np.arange(10), (50, 1))
    assert np.isclose(space["overlap"](same), 1)
    apart = np.arange(500).reshape(50, 10)
    assert space["overlap"](apart, pairs=20_000) < 0.03  # only a pair of the same user


def test_softmax_and_shortlist():
    space = functions("s10_no_support", {"softmax", "shortlist"}, {"np": np, "TAU": 0.1})
    s = np.random.default_rng(2).normal(size=(5, 40))
    p = space["softmax"](s)
    assert np.allclose(p.sum(axis=1), 1) and (p > 0).all()
    assert (np.argmax(p, axis=1) == np.argmax(s, axis=1)).all()
    hot = space["softmax"](s, tau=10.0)
    assert hot.max() < p.max()  # a higher temperature is closer to uniform
    q = space["softmax"](space["shortlist"](s, k=20))
    assert ((q > 0).sum(axis=1) == 20).all() and np.allclose(q.sum(axis=1), 1)


def test_ips_and_snips_on_a_known_bandit():
    rng = np.random.default_rng(3)
    n, k = 200_000, 5
    clicks = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    logger = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
    shown = rng.choice(k, n, p=logger)
    click = rng.random(n) < clicks[shown]
    target = 4  # always the best arm, which the logger rarely shows
    w = (shown == target) / logger[shown]
    assert abs(np.mean(w * click) - 0.5) < 0.02
    assert abs(np.sum(w * click) / np.sum(w) - 0.5) < 0.01
    assert abs(w.mean() - 1) < 0.05
    no_support = np.where(np.arange(k) == target, 0.0, logger / logger[:4].sum())
    seen = rng.choice(k, n, p=no_support)
    assert not (seen == target).any()  # IPS would read 0 for a value of 0.5
