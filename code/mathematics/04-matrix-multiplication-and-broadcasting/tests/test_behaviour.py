"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth04_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_with(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_product_is_composition():
    m = load_path("s02_product")
    assert np.allclose(m.C @ m.corner, m.A @ (m.B @ m.corner))
    assert np.allclose(m.C[:, 0], m.A @ m.B[:, 0])


def test_three_loops_equal_at():
    m = load_path("s03_loops")
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(4, 7)), rng.normal(size=(7, 2))
    assert np.allclose(m.product(A, B), A @ B)


def test_three_loops_mutant_with_swapped_indices_fails():
    scope = run_with("s03_loops", "A[i, k] * B[k, j]", "A[i, k] * B[k, 0]")
    assert not np.allclose(scope["product"](scope["A"], scope["B"]), scope["A"] @ scope["B"])


def test_mismatch_raises():
    A, B = np.zeros((2, 3)), np.zeros((3, 4))
    with pytest.raises(ValueError, match="matmul"):
        B @ A


def test_order_changes_picture_not_determinant():
    m = load_path("s05_order")
    assert not np.allclose(m.R @ m.S, m.S @ m.R)
    assert np.linalg.det(m.R @ m.S) == pytest.approx(np.linalg.det(m.S @ m.R))


def test_star_is_not_product():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert not np.allclose(A * np.eye(2), A)
    assert np.allclose(A @ np.eye(2), A)


def test_laws_hold_and_wrong_versions_fail():
    m = load_path("s07_laws")
    A, B = m.A, m.B
    assert np.allclose((A @ B).T, B.T @ A.T)
    assert not np.allclose((A @ B).T, A.T @ B.T)
    assert np.allclose(np.linalg.inv(A @ B), np.linalg.inv(B) @ np.linalg.inv(A))
    assert not np.allclose(np.linalg.inv(A @ B), np.linalg.inv(A) @ np.linalg.inv(B))


def test_batch_is_one_dot_per_row():
    m = load_path("s08_batch")
    assert np.allclose(m.by_hand, m.X @ m.w)


def test_broadcast_table():
    assert np.broadcast_shapes((5, 1, 3), (4, 1)) == (5, 4, 3)
    assert np.broadcast_shapes((1000, 1), (1000,)) == (1000, 1000)
    with pytest.raises(ValueError):
        np.broadcast_shapes((3, 2), (3,))


def test_square_wrong_axis_is_silent():
    m = load_path("s10_centring")
    assert np.abs(m.wrong.mean(axis=0)).max() > 1
    assert np.abs(m.right.mean(axis=0)).max() < 1e-12


def test_pairwise_agrees_with_loop():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    fast = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=-1))
    for i in range(30):
        for j in range(30):
            assert fast[i, j] == pytest.approx(np.linalg.norm(X[i] - X[j]))


def test_bug_makes_a_table_and_the_flat_line_wins():
    m = load_path("s13_grid")
    assert (m.pred - m.y).shape == (200, 200)
    assert m.slopes[m.bad.argmin()] == pytest.approx(0.0, abs=0.05)
    assert m.slopes[m.good.argmin()] == pytest.approx(3.0, abs=0.2)


def test_mutant_without_the_extra_axis_removes_the_bug():
    scope = run_with("s13_grid", "bad.append(((p - y) ** 2).mean())", "bad.append(((p[:, 0] - y) ** 2).mean())")
    assert scope["slopes"][np.array(scope["bad"]).argmin()] == pytest.approx(3.0, abs=0.2)


def test_guard_stops_the_bug():
    with pytest.raises(AssertionError, match="shapes differ"):
        load_path("s14_guard")


def test_chain_cost_matches_the_loops():
    m = load_path("s15_chain")
    assert m.cost(2, 3, 4) == 24
    assert m.left == 64_000_000
    assert m.right == 256_000_000
