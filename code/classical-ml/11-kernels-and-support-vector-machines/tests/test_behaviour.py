"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


KNN = load("s01_knn")
H = load("s04_hinge")
M = load("s05_smo_core")
R = load("s10_rings")


def test_knn_on_its_own_rows():
    X, y, _, _ = KNN.moons(100)
    assert np.mean(KNN.knn_predict(X, y, X, 1) == y) == 1.0


def test_smo_matches_library_on_rbf():
    X, y, _, _ = R.rings(150)
    alpha, b, _ = M.smo(R.rbf(X, X, 2.0), y, 1.0)
    model = SVC(C=1.0, kernel="rbf", gamma=2.0).fit(X, y)
    assert set(np.flatnonzero(alpha > 1e-6).tolist()) == set(model.support_.tolist())
    assert abs(b - model.intercept_[0]) < 0.01


def test_smo_mutant_with_one_partner_only_stops_short():
    """The first version of the chapter's solver. It must give a visibly worse dual than the real one."""

    def one_partner(K, y, C, sweeps=200):
        alpha, b, errors = np.zeros(len(y)), 0.0, -y.astype(float)
        for _ in range(sweeps):
            changed = 0
            for i in range(len(y)):
                r = errors[i] * y[i]
                if (r < -1e-3 and alpha[i] < C) or (r > 1e-3 and alpha[i] > 0):
                    j = int(np.argmax(np.abs(errors - errors[i])))
                    moved = None if j == i else M.step(i, j, K, y, C, alpha, errors, b)
                    if moved is not None:
                        b, changed = moved, changed + 1
            if not changed:
                break
        return alpha

    def dual(alpha, y, K):
        return alpha.sum() - 0.5 * (alpha * y) @ K @ (alpha * y)

    X, y, _, _ = R.rings(100)
    K = R.rbf(X, X, 2.0)
    assert dual(M.smo(K, y, 1.0)[0], y, K) > dual(one_partner(K, y, 1.0), y, K) + 1e-3


def test_constraint_and_box_hold():
    X, y = H.clouds(100)
    alpha, _, _ = M.smo(X @ X.T, y, 1.0)
    assert abs(np.sum(alpha * y)) < 1e-9
    assert alpha.min() >= -1e-12 and alpha.max() <= 1.0 + 1e-12


def test_only_support_vectors_matter():
    X, y = H.clouds(100)
    alpha, b, _ = M.smo(X @ X.T, y, 1.0)
    keep = alpha > 1e-6
    a2, b2, _ = M.smo(X[keep] @ X[keep].T, y[keep], 1.0)
    assert np.allclose(M.weights(alpha, y, X), M.weights(a2, y[keep], X[keep]), atol=1e-3)
    assert abs(b - b2) < 1e-3


def test_subgradient_reaches_near_smo():
    X, y = H.clouds(100)
    w, _ = H.hinge_fit(X, y, steps=8000)
    alpha, _, _ = M.smo(X @ X.T, y, 1.0)
    exact = M.weights(alpha, y, X)
    assert np.linalg.norm(w - exact) / np.linalg.norm(exact) < 0.2


def test_large_gamma_memorises():
    X, y, Xt, yt = R.rings(100, noise=0.15)
    alpha, b, _ = M.smo(R.rbf(X, X, 1e4), y, 1.0)
    assert np.mean(np.sign(R.decision(alpha, b, y, R.rbf(X, X, 1e4))) == y) == 1.0
    assert np.mean(np.sign(R.decision(alpha, b, y, R.rbf(Xt, X, 1e4))) == yt) < 0.7


def test_indefinite_similarity_has_pairs_with_the_wrong_curvature():
    X, _, _, _ = R.rings(100)
    K = -np.linalg.norm(X[:, None] - X[None, :], axis=2) ** 3 + np.tanh(3 * X @ X.T - 1)
    curve = np.diag(K)[:, None] + np.diag(K)[None, :] - 2 * K
    off = ~np.eye(len(X), dtype=bool)
    assert (curve[off] <= 1e-12).mean() > 0.001
