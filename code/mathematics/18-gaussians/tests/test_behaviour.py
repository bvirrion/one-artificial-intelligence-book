"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth18_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_density_area_and_fractions():
    m = load("s01_density")
    assert (m.density(m.grid) * (m.grid[1] - m.grid[0])).sum() == pytest.approx(1, abs=1e-8)
    assert (np.abs(m.x) < 1).mean() == pytest.approx(0.6827, abs=0.002)
    assert (np.abs(m.x) < 2).mean() == pytest.approx(0.9545, abs=0.002)


def test_variance_passed_as_scale_squares_it():
    m = load("s02_std_not_var")
    assert m.wrong.var() == pytest.approx(16, rel=0.01)
    assert m.right.var() == pytest.approx(4, rel=0.01)


def test_sums_add_means_and_variances():
    m = load("s03_sums")
    assert m.total.var() == pytest.approx(6.25, rel=0.01)
    assert (np.abs(m.z) < 1).mean() == pytest.approx(0.6827, abs=0.002)


def test_box_muller_gives_standard_normals():
    m = load("s04_box_muller")
    for v in (m.a, m.b):
        assert v.var() == pytest.approx(1, abs=0.005)
    assert abs((m.a * m.b).mean()) < 0.005


def test_mutant_box_muller_without_the_two():
    m = mutated("s04_box_muller", "np.sqrt(-2 * np.log(1 - u1))", "np.sqrt(-np.log(1 - u1))")
    assert m["a"].var() == pytest.approx(0.5, abs=0.005)


def test_rotation_keeps_the_covariance():
    m = load("s05_rotation")
    assert np.abs(np.cov(m.rotated.T) - np.eye(5)).max() < 0.005


def test_correlated_pair():
    m = load("s06_correlated")
    assert np.cov(m.x1, m.x2)[0, 1] == pytest.approx(0.8, abs=0.003)
    assert m.x2.var() == pytest.approx(1, abs=0.003)


def test_eigen_axes_decorrelate():
    m = load("s07_ellipse")
    assert m.values == pytest.approx([0.2, 2.8])
    c = np.cov(m.along.T)
    assert abs(c[0, 1]) < 0.005
    assert c.diagonal() == pytest.approx(m.values, rel=0.01)


def test_cholesky_sampler():
    m = load("s08_cholesky")
    assert np.abs(m.L @ m.L.T - m.S).max() < 1e-12
    assert np.abs(np.cov(m.x.T) - m.S).max() < 0.01


def test_wrong_factor_squares():
    m = load("s09_wrong_factor")
    assert np.abs(np.cov(m.x.T) - m.S @ m.S).max() < 0.03
    assert np.abs(m.got.T @ m.want).diagonal() == pytest.approx([1, 1], abs=1e-3)


def test_not_positive_definite_raises():
    with pytest.raises(np.linalg.LinAlgError):
        runpy.run_path(str(STEPS / "s10_not_pd.py"), run_name="__main__")


def test_negative_variance_combination():
    S = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
    a = np.array([1.0, -1.0, -1.0])
    assert a @ S @ a == pytest.approx(-2.4)
    assert np.linalg.eigvalsh(S).min() == pytest.approx(-0.8)


def test_density_underflows_and_logs_do_not():
    m = load("s11_log_density")
    assert np.prod(m.phi(m.x)) == 0.0
    assert m.log_density(m.x) - m.log_density(m.y) == pytest.approx(103.0, abs=0.05)


def test_log_density_by_factor_matches_scipy():
    m = load("s12_solve")
    assert m.log_density(m.x, m.mu, m.S) == pytest.approx(m.multivariate_normal(m.mu, m.S).logpdf(m.x), abs=1e-6)
    assert np.linalg.det(m.S) == 0.0


def test_mutant_forgetting_the_log_determinant():
    m = mutated("s12_solve", " - np.log(np.diag(L)).sum()", "")
    good = load("s12_solve")
    assert abs(m["log_density"](m["x"], m["mu"], m["S"]) - good.multivariate_normal(good.mu, good.S).logpdf(good.x)) > 100


def test_marginal_is_the_block():
    m = load("s13_marginal")
    assert np.abs(np.cov(m.x[:, [0, 2]].T) - m.S[np.ix_([0, 2], [0, 2])]).max() < 0.02


def test_conditional_formula_matches_slices():
    m = load("s14_conditional")
    for b in (-2.0, -1.0, 0.0):
        keep = m.x[np.abs(m.x[:, 1] - b) < 0.02, 0]
        assert keep.mean() == pytest.approx(m.mu[0] + 1.2 * (b - m.mu[1]), abs=0.02)
        assert keep.var() == pytest.approx(0.56, abs=0.02)
    assert m.line == pytest.approx([2.2, 1.2], abs=0.003)


def test_shell():
    m = load("s15_shell")
    assert m.norms.min() > 28
    assert m.norms.std() == pytest.approx(1 / np.sqrt(2), abs=0.05)
    assert m.cosines.std() == pytest.approx(1 / np.sqrt(1000), rel=0.02)


def test_uncorrelated_but_dependent():
    m = load("s16_uncorrelated")
    assert abs(((m.x - m.x.mean()) * (m.y - m.y.mean())).mean()) < 0.005
    assert np.array_equal(np.abs(m.x), np.abs(m.y))
    assert ((m.x + m.y) == 0).mean() == pytest.approx(0.5, abs=0.002)
