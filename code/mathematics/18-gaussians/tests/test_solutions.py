"""The numbers the solutions quote, recomputed from the exercise scripts."""
import importlib.util
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
EX = CH / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth18x_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_two_sigma_tail():
    assert (1 - 0.9544) / 2 == pytest.approx(0.023, abs=5e-4)


def test_sum_scale():
    assert math.sqrt(13) == pytest.approx(3.606, abs=5e-4)


def test_hand_cholesky():
    L = np.linalg.cholesky(np.array([[4.0, 2.0], [2.0, 3.0]]))
    assert L == pytest.approx(np.array([[2, 0], [1, math.sqrt(2)]]))
    assert 2 / math.sqrt(12) == pytest.approx(0.577, abs=5e-4)


def test_linear_map(capsys):
    m = load("linear_map")
    assert m.A @ m.S @ m.A.T == pytest.approx(np.array([[5.4, 3.6], [3.6, 4.3]]))
    assert m.a @ m.S @ m.a == pytest.approx(2.5)
    out = run("linear_map", capsys)
    assert "sample 2.496" in out


def test_outlier_points():
    m = load("outlier")
    along = m.mahalanobis(np.array([[1.5, 0.9]]), m.S)[0]
    across = m.mahalanobis(np.array([[-0.6, 0.9]]), m.S)[0]
    assert along == pytest.approx(1.061, abs=5e-4)
    assert across == pytest.approx(2.419, abs=5e-4)
    assert math.exp(-(along ** 2) / 2) == pytest.approx(0.570, abs=5e-4)
    assert math.exp(-(across ** 2) / 2) == pytest.approx(0.054, abs=5e-4)


@pytest.mark.reference
def test_outlier_digits(capsys):
    out = run("outlier", capsys)
    for piece in ("2.006", "9.987", "99.971", "0.5689", "0.0536", "1.749", "1.082"):
        assert piece in out


@pytest.mark.reference
def test_shell_digits(capsys):
    out = run("shell", capsys)
    for piece in ("3.003", "0.654", "0.698", "0.708"):
        assert piece in out


def test_block(capsys):
    m = load("block")
    mean, variance = m.conditional(m.mu, m.S, m.KEEP, m.GIVEN, np.array([0.0, 1.0]))
    assert mean[0] == pytest.approx(2.0709, abs=5e-5)
    assert variance[0, 0] == pytest.approx(0.5461, abs=5e-5)
    assert 1 / np.linalg.inv(m.S)[0, 0] == pytest.approx(variance[0, 0])


@pytest.mark.reference
def test_block_slice(capsys):
    out = run("block", capsys)
    assert "slice: 3623 rows, mean 2.0902  variance 0.5539" in out


def test_eig_sampler():
    m = load("eig_sampler")
    B = m.eig_factor(m.S)
    assert np.abs(B @ B.T - m.S).max() < 1e-12
    Q = np.linalg.solve(np.linalg.cholesky(m.S), B)
    assert Q @ Q.T == pytest.approx(np.eye(2))


def test_sensors_formulas():
    m = load("sensors")
    gain, mean, variance = m.posterior(m.joint(), np.array([3.0, 5.0]))
    assert gain == pytest.approx([0.7937, 0.1984], abs=5e-5)
    assert mean == pytest.approx(3.3730, abs=5e-5)
    v = 1 / (1 / 100 + 1 + 1 / 4)
    assert variance == pytest.approx(v)
    assert gain == pytest.approx([v, v / 4])


def test_sensors_weights():
    m = load("sensors")
    assert m.mixed_variance(0.5, 1, 2, 0) == pytest.approx(1.25)
    assert m.mixed_variance(0.8, 1, 2, 0) == pytest.approx(0.8)
    expected = {0.3: (0.992, 0.958), 0.5: (1.120, 1.000), 0.8: (1.312, 0.800), 0.9: (1.376, 0.543)}
    for rho, (mixed, best) in expected.items():
        assert m.mixed_variance(0.8, 1, 2, rho) == pytest.approx(mixed, abs=5e-4)
        assert m.best_variance(1, 2, rho) == pytest.approx(best, abs=5e-4)


def test_best_variance_is_the_minimum():
    m = load("sensors")
    for rho in (0.0, 0.3, 0.9):
        grid = np.linspace(-1, 3, 40_001)
        assert m.mixed_variance(grid, 1, 2, rho).min() == pytest.approx(m.best_variance(1, 2, rho), abs=1e-6)


@pytest.mark.reference
def test_sensors_digits(capsys):
    out = run("sensors", capsys)
    for piece in ("2873 rows  mean 3.3733  variance 0.8001", "0.9901", "mean 3.3730  variance 0.7937", "0.5005"):
        assert piece in out


def test_ensemble_floor():
    assert [(1 + (n - 1) * 0.5) / n for n in (10, 100)] == pytest.approx([0.55, 0.505])


def test_midpoint_norm():
    assert math.sqrt(1000) == pytest.approx(31.6, abs=0.05)
    assert math.sqrt(500) == pytest.approx(22.4, abs=0.05)
    assert (math.sqrt(1000) - math.sqrt(500)) / math.sqrt(0.5) == pytest.approx(13, abs=0.1)
