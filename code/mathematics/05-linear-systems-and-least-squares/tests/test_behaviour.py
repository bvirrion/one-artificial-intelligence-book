"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth05_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_with(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_elimination_gets_the_prices():
    m = load_path("s01_elimination")
    assert (m.coffee, m.cake) == (2.0, 3.0)


def test_elimination_mutant_with_wrong_factor_fails():
    scope = run_with("s01_elimination", "factor = a[1][0] / a[0][0]", "factor = a[0][0] / a[1][0]")
    assert scope["a"][1][0] != 0.0


def test_solve_beats_inv_on_residual():
    m = load_path("s03_solve_or_inv")
    assert np.abs(m.A @ m.by_solve - m.b).max() < 1e-3 * np.abs(m.A @ m.by_inv - m.b).max()
    assert np.abs(m.by_solve - m.truth).max() > 0.01


def test_singular_raises():
    with pytest.raises(np.linalg.LinAlgError):
        load_path("s04_singular")


def test_rank_detects_reach():
    m = load_path("s05_rank")
    assert np.linalg.matrix_rank(m.duplicated) == 2
    assert np.linalg.matrix_rank(np.column_stack([m.duplicated, m.in_reach])) == 2
    assert np.linalg.matrix_rank(np.column_stack([m.duplicated, m.out_of_reach])) == 3


def test_nudge_gives_huge_coefficients_and_small_residual():
    m = load_path("s06_nudge")
    assert np.abs(m.x).min() > 1e11
    assert np.abs(m.A @ m.x - m.b).max() < 1e-2
    assert np.abs(m.x[0]) / np.abs(np.linalg.solve(m.B, m.b)[0]) == pytest.approx(2.0, rel=0.01)


def test_tall_raises():
    with pytest.raises(np.linalg.LinAlgError, match="square"):
        load_path("s07_fifty")


def test_projection_wins_among_nearby():
    m = load_path("s08_one_direction")
    assert m.a @ m.r == pytest.approx(0.0)
    best = np.linalg.norm(m.r)
    for t in np.linspace(m.t - 1, m.t + 1, 21):
        assert np.linalg.norm(m.y - t * m.a) >= best - 1e-12


def test_projection_mutant_without_the_division_loses_the_angle():
    scope = run_with("s08_one_direction", "t = (a @ y) / (a @ a)", "t = a @ y")
    assert abs(scope["a"] @ scope["r"]) > 1


def test_normal_equations_agree_with_lstsq_and_right_angle():
    m = load_path("s10_line")
    assert np.allclose(m.by_normal, m.by_lstsq)
    assert np.abs(m.X.T @ m.r).max() < 1e-11
    assert abs(m.r.mean()) < 1e-12


def test_no_intercept_has_biased_mean():
    m = load_path("s11_no_intercept")
    assert abs(m.r0.mean()) > 0.2
    assert abs(m.z.T @ m.r0).max() < 1e-10
    assert np.linalg.norm(m.r0) > np.linalg.norm(m.r)


def test_duplicate_keeps_the_fit_and_loses_the_coefficients():
    m = load_path("s12_duplicate")
    assert np.linalg.matrix_rank(m.X) == 2
    assert np.linalg.norm(m.y - m.X @ m.other) == pytest.approx(7.0476, abs=1e-3)
    assert np.linalg.norm(m.y - m.Z @ m.w) == pytest.approx(7.0476, abs=1e-3)
    assert np.linalg.norm(m.other) > 3


def test_projection_matrix_properties():
    m = load_path("s13_projection_matrix")
    assert np.allclose(m.P @ m.P, m.P)
    assert np.allclose(m.P, m.P.T)
    assert np.trace(m.P) == pytest.approx(2.0)


def test_polynomial_training_error_falls_and_truth_error_rises():
    m = load_path("s14_polynomial")
    errors = []
    for degree in (1, 2, 5, 15):
        V = np.vander(m.x, degree + 1, increasing=True)
        c = np.linalg.lstsq(V, m.y, rcond=None)[0]
        errors.append(np.linalg.norm(m.y - V @ c))
    assert errors == sorted(errors, reverse=True)
