"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth07_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_with(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant", "__file__": str(STEPS / f"{step}.py")}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_sweep_matches_singular_values():
    m = load_path("s02_svd")
    assert m.stretch.max() == pytest.approx(m.S[0], abs=1e-4)
    assert m.stretch.min() == pytest.approx(m.S[1], abs=1e-4)


def test_stages_reach_the_product():
    m = load_path("s03_three_stages")
    assert np.allclose(m.step3, m.A @ m.p)
    assert np.linalg.norm(m.step1) == pytest.approx(np.linalg.norm(m.p))


def test_vh_twice_keeps_singular_values_and_misses_a():
    m = load_path("s04_transposed")
    assert np.abs(m.wrong - m.A).max() > 1
    assert np.allclose(np.linalg.svd(m.wrong)[1], m.S)


def test_table_shapes():
    m = load_path("s05_table")
    assert np.linalg.svd(m.table, full_matrices=False)[0].shape == (6, 3)
    assert np.linalg.svd(m.table)[0].shape == (6, 6)


def test_memory_numbers():
    U, _, _ = np.linalg.svd(np.zeros((50, 2)) + np.eye(50, 2))
    assert U.shape == (50, 50)
    assert 5000 * 5000 * 8 / 1e6 == 200
    assert 5000 * 20 * 8 / 1e6 == 0.8


def test_numerical_rank():
    m = load_path("s07_rank")
    assert m.S[-1] < 1e-14
    assert np.linalg.matrix_rank(m.D) == 3
    assert np.linalg.matrix_rank(m.N) == 4
    assert np.linalg.matrix_rank(m.N, tol=1e-8) == 3


def test_squaring_loses_the_small_value():
    m = load_path("s08_squaring")
    assert abs(m.by_svd[3] - m.true[3]) / m.true[3] < 1e-5
    assert np.isnan(m.by_eig[3]) or abs(m.by_eig[3] - m.true[3]) / m.true[3] > 1e-2


def test_squaring_mutant_svd_of_a_squared_also_loses_it():
    m = load_path("s08_squaring")
    s = np.sqrt(np.linalg.svd(m.A.T @ m.A, compute_uv=False))
    assert abs(s[3] - m.true[3]) / m.true[3] > 1e-2


def test_error_equals_tail():
    m = load_path("s10_eckart_young")
    assert m.best_error == pytest.approx(np.sqrt((m.S[3:] ** 2).sum()))
    assert min(m.random_factors + m.nudged) > m.best_error


def test_truncation_mutant_keeping_the_wrong_end_is_worse():
    scope = run_with("s10_eckart_young", "best = (U[:, :k] * S[:k]) @ Vh[:k]", "best = (U[:, -k:] * S[-k:]) @ Vh[-k:]")
    assert scope["best_error"] > 1.5 * np.sqrt((scope["S"][3:] ** 2).sum())


def test_conditioning_bound():
    m = load_path("s11_conditioning")
    A = m.hilbert(6)
    U, S, Vh = np.linalg.svd(A)
    x = Vh[0]
    b = A @ x
    db = 1e-12 * U[:, -1]
    moved = np.linalg.solve(A, b + db) - x
    assert (np.linalg.norm(moved) / np.linalg.norm(x)) / (np.linalg.norm(db) / np.linalg.norm(b)) == pytest.approx(S[0] / S[-1], rel=1e-3)


def test_pinv_from_pieces():
    m = load_path("s12_pinv")
    assert np.allclose(m.Xp, np.linalg.pinv(m.X))
    assert m.w[1] == pytest.approx(m.w[2])


def test_pinv_mutant_no_cutoff_explodes():
    scope = run_with("s12_pinv", "keep = S > S.max() * 1e-12", "keep = S > 0")
    assert np.abs(scope["w"]).max() > 1e6 or np.abs(scope["Xp"]).max() > 1e6


def test_cutoff_residual_is_blind():
    m = load_path("s13_cutoff")
    low = np.linalg.pinv(m.A, rcond=1e-16) @ m.b
    mid = np.linalg.pinv(m.A, rcond=1e-6) @ m.b
    assert np.linalg.norm(low) > 1e5 * np.linalg.norm(mid)
    assert np.linalg.norm(m.A @ low - m.b) == pytest.approx(np.linalg.norm(m.A @ mid - m.b), rel=0.1)


def test_signs_free_products_fixed():
    m = load_path("s14_signs")
    assert np.allclose((m.Uf * m.S) @ m.Vf, m.A)
    assert np.allclose(np.outer(m.Vh[1], m.Vh[1]), np.outer(m.V[:, 1], m.V[:, 1]))
