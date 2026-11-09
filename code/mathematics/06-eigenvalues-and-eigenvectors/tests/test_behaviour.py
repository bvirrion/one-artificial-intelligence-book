"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth06_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_with(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_overflow_order():
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    v = np.array([1.0, 0.0])
    first_norm, first_vec = None, None
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(1, 601):
            v = A @ v
            if first_norm is None and np.isinf(np.linalg.norm(v)):
                first_norm = k
                assert np.isfinite(v).all()
                assert (v / np.linalg.norm(v)).tolist() == [0.0, 0.0]
            if first_vec is None and np.isinf(v).any():
                first_vec = k
    assert first_norm == 277 and first_vec == 553


def test_all_starts_reach_one_direction():
    m = load_path("s03_normalise")
    assert m.ends.std(axis=0).max() < 1e-12


def test_mutant_without_normalising_loses_the_direction():
    scope = run_with("s03_normalise", "        v = v / np.linalg.norm(v)\n", "")
    ends = scope["power"](scope["A"], np.array([1.0, 0.0]), 50)
    assert np.linalg.norm(ends) > 1e20


def test_rayleigh_equals_the_exact_root():
    m = load_path("s04_rayleigh")
    assert m.rayleigh == pytest.approx((5 + np.sqrt(5)) / 2)


def test_rate_matches_ratio():
    m = load_path("s05_rate")
    for A in (np.array([[2.0, 1.0], [1.0, 3.0]]), np.array([[4.0, 1.0], [1.0, 3.5]])):
        err, values = m.errors(A, 12)
        slope = np.polyfit(np.arange(12), np.log(err), 1)[0]
        assert np.exp(slope) == pytest.approx(values[0] / values[1], abs=0.005)


def test_columns_are_eigenvectors_and_rows_are_not():
    m = load_path("s06_columns")
    assert np.allclose(m.A @ m.V[:, 1], m.values[1] * m.V[:, 1])
    assert not np.allclose(m.A @ m.V[1, :], m.values[1] * m.V[1, :])


def test_eigh_is_ascending():
    m = load_path("s07_eigh_order")
    assert (np.diff(m.values) > 0).all()
    assert m.V[:, 0] @ m.A @ m.V[:, 0] == pytest.approx(m.values[0])
    assert np.allclose(np.sort(np.linalg.eig(m.A)[0]), m.values)


def test_diagonal_stays_and_rounding_rescues():
    m = load_path("s08_orthogonal_start")
    assert m.D[0, 0] == 3.0 and m.v @ m.A @ m.v == pytest.approx(3.618034, abs=1e-5)


def test_equal_size_never_settles():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    v = np.array([1.0, 0.0])
    for _ in range(100):
        new = A @ v
        assert np.linalg.norm(new - v) > 1
        v = new


def test_rotation_is_complex_of_size_one():
    m = load_path("s10_rotation")
    assert np.iscomplexobj(m.values)
    assert np.allclose(np.abs(m.values), 1)


def test_spectral_rebuild():
    m = load_path("s11_spectral")
    assert np.allclose(m.V @ m.L @ m.V.T, m.A)
    assert np.allclose(m.rebuilt, m.A)


def test_powers_agree():
    m = load_path("s12_power_of_a")
    assert np.abs(m.P - m.Q).max() / np.abs(m.P).max() < 1e-13


def test_deflation_finds_the_second():
    m = load_path("s13_deflation")
    values = np.linalg.eigvalsh(m.A)
    assert m.l1 == pytest.approx(values[-1])
    assert m.l2 == pytest.approx(values[-2])


def test_deflation_mutant_without_the_subtraction_finds_the_first_again():
    scope = run_with("s13_deflation", "D = A - l1 * np.outer(v1, v1)", "D = A")
    assert scope["l2"] == pytest.approx(scope["l1"])


def test_xtx_has_no_negative_eigenvalue():
    m = load_path("s14_definite")
    assert m.values.min() >= -1e-10
    assert np.linalg.eigvalsh(m.Y.T @ m.Y).min() > -1e-10
