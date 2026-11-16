"""What ch. 21 relies on, checked in CI on small generated inputs, never on MovieLens:
the split by time within each user, histories and top-k exclusion, the vectorised half
step and explicit MF's ridge step against direct solves, the predicted rating's clip,
the acceptance test's verdicts, and the simulated user's click chance."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import movies  # noqa: E402  (reads nothing at import)


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


def frame():
    rng = np.random.default_rng(0)
    rows = [(u, int(i), 3.0, int(t)) for u in range(4)
            for t, i in enumerate(rng.permutation(30)[: 12 + 3 * u])]
    r = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
    return r.sample(frac=1, random_state=1).sort_values(["user", "ts"]).reset_index(drop=True)


def test_split_is_by_time_within_each_user():
    r = frame()
    train, valid, test = movies.split(r)
    assert len(train) + len(valid) + len(test) == len(r)
    for u, g in r.groupby("user"):
        assert list(test[test.user == u].ts) == list(g.ts[-5:])
        assert list(valid[valid.user == u].ts) == list(g.ts[-10:-5])
        assert train[train.user == u].ts.max() < valid[valid.user == u].ts.min()


def test_histories_and_top_k_exclude_what_was_seen():
    r = frame()
    h = movies.histories(r[r.user != 2], 4)
    assert len(h[2]) == 0 and list(h[0]) == list(r[r.user == 0].item)
    scores = np.tile(np.arange(30.0), (4, 1))
    top = movies.top_k(scores, h, 5)
    for u in range(4):
        assert not np.isin(top[u], h[u]).any()
        assert (np.diff(scores[u, top[u]]) <= 0).all()
    assert list(top[2]) == [29, 28, 27, 26, 25]


def test_half_step_matches_the_row_by_row_solve():
    rng = np.random.default_rng(0)
    C = sp.random(20, 9, density=0.3, random_state=1, format="csr") * 10
    Y = rng.normal(size=(9, 3))
    fast = movies.half_step(Y, C, 2.0)
    for r in range(20):
        lo, hi = C.indptr[r], C.indptr[r + 1]
        idx, c = C.indices[lo:hi], C.data[lo:hi]
        A = Y.T @ Y + (Y[idx].T * c) @ Y[idx] + 2.0 * np.eye(3)
        assert np.allclose(fast[r], np.linalg.solve(A, (1 + c) @ Y[idx]))


def test_ridge_step_and_predicted_rating():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(6, 2))
    rows, cols = np.array([0, 0, 0, 1, 1]), np.array([1, 2, 4, 0, 5])
    values = rng.normal(size=5)
    X = movies.ridge_step(Y, rows, cols, values, 2, 0.5)
    for r in range(2):
        m = rows == r
        A = Y[cols[m]].T @ Y[cols[m]] + 0.5 * np.eye(2)
        assert np.allclose(X[r], np.linalg.solve(A, Y[cols[m]].T @ values[m]))
    p = {"mu": np.array(3.5), "bu": np.array([2.0, -4.0]), "bi": np.zeros(3),
         "Xe": np.zeros((2, 1)), "Ye": np.zeros((3, 1))}
    out = movies.predicted_rating(p, np.array([0, 1]), np.array([[0, 1], [1, 2]]))
    assert (out[0] == 5.0).all() and (out[1] == 0.5).all()  # clipped to the scale


def test_acceptance_verdicts():
    from lab.evalstats import paired_bootstrap

    printed = []
    space = functions("s01_acceptance", {"accept"},
                      {"paired_bootstrap": paired_bootstrap, "print": printed.append})
    rng = np.random.default_rng(0)
    base = rng.random(500)
    assert not space["accept"]("same", base, base)
    assert space["accept"]("better", base + 0.05 + 0.01 * rng.normal(size=500), base)
    assert printed[0].endswith("FAIL") and printed[1].endswith("PASS")


def test_click_chance():
    space = functions("s06_simulator", {"click_chance"},
                      {"np": np, "affinity": np.array([[0.0, 0.5, 1.0]]),
                       "LOOK": np.array([1.0, 0.5, 1 / 3]), "A": -4.0, "B": 8.0})
    p = space["click_chance"](np.array([[2, 1, 0]]))
    sig = 1 / (1 + np.exp(-np.array([4.0, 0.0, -4.0])))
    assert np.allclose(p, sig * [1.0, 0.5, 1 / 3])
