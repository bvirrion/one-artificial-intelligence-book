"""What ch. 14 relies on, checked in CI on a small generated shop: the leave-last-out split
holds out each user's last new item and nothing after it; top_k never recommends a viewed
item; the weighted loss computed through the Gram matrices equals the sum over every cell;
each ALS half-step is the exact weighted ridge solution and the loss never rises; and the
fold-in of a user equals that user's row of a half-step."""
import ast
from pathlib import Path

import numpy as np
import pytest
from lab.recsim import make_recsim

HERE = Path(__file__).resolve().parents[1]


def definitions(step, **names):
    """A step's imports, functions and upper-case constants, without its run."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    space = dict(names)
    for node in tree.body:
        upper = isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper()
                                                      for t in node.targets)
        if upper or isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            try:
                exec(compile(ast.Module([node], []), step, "exec"), space)
            except (NameError, KeyError):
                pass
    return space


WORLD = make_recsim(seed=5, users=300, items=120, days=40)
S = definitions("s10_cold_user", world=WORLD)
LOG = WORLD.log()


def test_split_and_top_k():
    train, test = S["leave_last_out"](LOG)
    last_ts = LOG.groupby("user").ts.max()
    assert (test.ts.to_numpy() == last_ts[test.user].to_numpy()).all()
    assert train.groupby("user").ts.max().reindex(test.user).lt(test.ts.to_numpy()).all()
    seen = set(zip(train.user, train.item, strict=True))
    assert not any((u, i) in seen for u, i in zip(test.user, test.item, strict=True))
    R = S["matrix"](train)
    users = test.user.to_numpy()
    ranked = S["top_k"](np.random.default_rng(0).random((len(users), WORLD.n_items)), users, R, k=10)
    assert not (R[users].toarray()[np.arange(len(users))[:, None], ranked] > 0).any()


def test_weighted_loss_matches_brute_force():
    R = S["matrix"](LOG)
    rng = np.random.default_rng(1)
    X, Y = rng.normal(0, 0.3, (R.shape[0], 4)), rng.normal(0, 0.3, (R.shape[1], 4))
    dense = R.toarray()
    c, p = 1 + S["ALPHA"] * dense, (dense > 0).astype(float)
    brute = np.sum(c * (p - X @ Y.T) ** 2) + 0.5 * (np.sum(X ** 2) + np.sum(Y ** 2))
    assert S["weighted_loss"](X, Y, R, 0.5) == pytest.approx(brute, rel=1e-9)


def test_half_step_is_exact_and_als_descends():
    R = S["matrix"](LOG)
    rng = np.random.default_rng(2)
    Y = rng.normal(0, 0.3, (R.shape[1], 4))
    C = R.tocsr().astype(float)
    C.data = S["ALPHA"] * C.data
    X = S["half_step"](Y, C, 2.0)
    dense = R.toarray()
    u = int(np.argmax(dense.sum(axis=1)))
    cu, pu = 1 + S["ALPHA"] * dense[u], (dense[u] > 0).astype(float)
    exact = np.linalg.solve(Y.T @ (cu[:, None] * Y) + 2.0 * np.eye(4), Y.T @ (cu * pu))
    assert np.allclose(X[u], exact)
    losses = []
    Xa, Ya = rng.normal(0, 0.01, (R.shape[0], 4)), Y
    for _ in range(4):
        Xa = S["half_step"](Ya, C, 2.0)
        losses.append(S["weighted_loss"](Xa, Ya, R, 2.0))
        Ya = S["half_step"](Xa, C.T.tocsr(), 2.0)
        losses.append(S["weighted_loss"](Xa, Ya, R, 2.0))
    assert all(b <= a + 1e-6 for a, b in zip(losses, losses[1:], strict=False))


def test_fold_in_equals_a_row_of_the_half_step():
    R = S["matrix"](LOG)
    Y = np.random.default_rng(3).normal(0, 0.3, (R.shape[1], 4))
    C = R.tocsr().astype(float)
    C.data = S["ALPHA"] * C.data
    X = S["half_step"](Y, C, 50.0)
    u = 7
    seen = np.repeat(np.arange(R.shape[1]), R[u].toarray().ravel().astype(int))
    assert np.allclose(S["fold_in"](seen, Y), X[u])
