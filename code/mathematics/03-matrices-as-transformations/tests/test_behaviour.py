"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_with(step, old, new):
    """Run a step with one line changed, and return its globals."""
    source = (STEPS / step).read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


@pytest.fixture(scope="module")
def rot():
    return load_path(STEPS / "s05_rotation.py", "mth03_s05")


def test_matvec_by_rows_equals_at():
    m = load_path(STEPS / "s03_product.py", "mth03_s03")
    rng = np.random.default_rng(1)
    for _ in range(20):
        A, v = rng.normal(size=(2, 2)), rng.normal(size=2)
        assert np.allclose(m.times(A, v), A @ v)


def test_times_mutant_using_columns_is_caught():
    scope = run_with("s03_product.py", "for row in M]", "for row in M.T]")
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    v = np.array([1.0, -1.0])
    assert not np.allclose(scope["times"](A, v), A @ v)


def test_columns_are_images_of_axes():
    A = np.random.default_rng(2).normal(size=(2, 2))
    assert np.array_equal(A @ np.array([1.0, 0.0]), A[:, 0])
    assert np.array_equal(A @ np.array([0.0, 1.0]), A[:, 1])


def test_rotation_turns_by_the_angle(rot):
    for deg in (10, 30, 77, -40):
        R = rot.rotation(np.radians(deg))
        p = np.array([3.0, 5.0])
        assert rot.turned_by(p, R @ p) == pytest.approx(deg)
        assert np.linalg.norm(R @ p) == pytest.approx(np.linalg.norm(p))


def test_rotation_mutant_with_swapped_sign_turns_the_other_way():
    scope = run_with("s05_rotation.py", "return np.array([[c, -s],", "return np.array([[c, s],")
    R = scope["rotation"](np.radians(30))
    p = np.array([3.0, 5.0])
    # the sign error makes it a different map, which the length check notices first
    assert not np.isclose(np.linalg.norm(R @ p), np.linalg.norm(p))


def test_degrees_mutant_is_only_caught_by_measuring_the_angle(rot):
    R = rot.rotation(30)
    p = np.array([3.0, 5.0])
    assert np.linalg.norm(R @ p) == pytest.approx(np.linalg.norm(p))
    assert rot.turned_by(p, R @ p) == pytest.approx(-81.1266, abs=1e-3)


def test_rows_apply_the_transpose(rot):
    R = rot.rotation(np.radians(30))
    assert np.allclose(rot.F @ R, (R.T @ rot.F.T).T)
    assert not np.allclose(rot.F @ R, (R @ rot.F.T).T)
    assert np.allclose(R.T, rot.rotation(np.radians(-30)))


def test_area_is_the_determinant_with_sign():
    a = load_path(STEPS / "s08_area.py", "mth03_s08")
    assert a.area(a.F) == pytest.approx(8.0)
    for M in a.maps.values():
        assert a.area((M @ a.F.T).T) / 8.0 == pytest.approx(np.linalg.det(M))


def test_area_mutant_without_the_half_is_caught():
    scope = run_with("s08_area.py", "return 0.5 * np.sum", "return 1.0 * np.sum")
    assert scope["area"](scope["F"]) == pytest.approx(16.0)


def test_mystery_is_read_and_fits_all_points():
    m = load_path(STEPS / "s09_mystery.py", "mth03_s09")
    assert np.allclose(m.M, [[0.8, -0.6], [0.6, 0.8]])
    assert np.allclose((m.M @ m.before.T).T, m.after)


def test_mystery_mutant_forgetting_to_divide_by_five_misses():
    scope = run_with("s09_mystery.py", "col2 = after[9] / 5", "col2 = after[9]")
    assert np.abs(scope["predicted"] - scope["after"]).max() > 1


def test_linearity_test_separates_the_three():
    m = load_path(STEPS / "s10_linearity.py", "mth03_s10")
    assert m.is_linear(m.by_matrix)
    assert not m.is_linear(m.translate)
    assert not m.is_linear(m.squares)


def test_linearity_test_without_scaling_rule_still_catches_translate():
    scope = run_with("s10_linearity.py", "if not np.allclose(f(t * a), t * f(a)):", "if False:")
    assert not scope["is_linear"](scope["translate"])


def test_singular_raises_and_almost_singular_does_not():
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(np.array([[1.0, 2.0], [2.0, 4.0]]))
    M = np.array([[0.1, 0.7], [0.3, 2.1]])
    Minv = np.linalg.inv(M)
    assert np.abs(Minv).max() > 1e15
    assert not np.allclose(Minv @ M, np.eye(2))


def test_inverse_formula_and_rotation_transpose():
    m = load_path(STEPS / "s13_inverse.py", "mth03_s13")
    assert np.allclose(m.inverse2(m.M), np.linalg.inv(m.M))
    assert np.abs(m.back - m.F).max() < 1e-14
    assert np.abs(m.R.T - np.linalg.inv(m.R)).max() < 1e-15


def test_inverse_formula_mutant_with_wrong_sign_fails_the_trip():
    scope = run_with("s13_inverse.py", "[-c, a]", "[c, a]")
    assert np.abs(scope["back"] - scope["F"]).max() > 0.1


def test_forward_has_holes_and_backward_none():
    f = load_path(STEPS / "s14_forward.py", "mth03_s14")
    b = load_path(STEPS / "s15_backward.py", "mth03_s15")
    assert f.holes > 300
    assert b.holes == 0


def test_backward_mutant_using_R_not_its_inverse_turns_the_wrong_way():
    good = load_path(STEPS / "s15_backward.py", "mth03_s15b")
    bad = run_with("s15_backward.py", "Rinv = R.T", "Rinv = R")
    both = ~np.isnan(good.out) & ~np.isnan(bad["out"])
    assert np.abs(good.out[both] - bad["out"][both]).mean() > 5
