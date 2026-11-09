"""The numbers the solutions quote, recomputed from the exercise scripts."""
import importlib.util
import math
import runpy
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

CH = Path(__file__).resolve().parents[1]
EX = CH / "exercises"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth20x_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_die_chebyshev():
    assert 35 / 12 / 0.01 / 0.05 == pytest.approx(5833.3, abs=0.1)


def test_pi_samples():
    p = math.pi / 4
    assert 4 * math.sqrt(p * (1 - p)) == pytest.approx(1.642, abs=5e-4)
    assert (4 * math.sqrt(p * (1 - p)) / 0.001) ** 2 == pytest.approx(2.7e6, rel=0.01)


def test_sixty_heads():
    assert 0.5 * math.erfc(2 / math.sqrt(2)) == pytest.approx(0.023, abs=5e-4)
    assert 0.5 * math.erfc(1.9 / math.sqrt(2)) == pytest.approx(0.029, abs=5e-4)
    assert binom.sf(59, 100, 0.5) == pytest.approx(0.028, abs=5e-4)


def test_ball_fraction(capsys):
    out = run("ball_fraction", capsys)
    for piece in ("2.490e-03", "4.005e+04", "2.461e-08", "4.063e+09", "1.537e-28", "6.507e+29"):
        assert piece in out


def test_weight_mean(capsys):
    out = run("weight_mean", capsys)
    for piece in ("0.9999", "1.0000", "0.9994", "0.9745", "0.9199", "0.0008", "0.0068", "0.0433"):
        assert piece in out


def test_optimal(capsys):
    out = run("optimal", capsys)
    assert "estimate 1.000000" in out
    assert "estimate 1.0229 +- 0.0442" in out


@pytest.mark.reference
def test_snis_bias_digits(capsys):
    out = run("snis_bias", capsys)
    for piece in ("0.07366 +- 0.00092", "0.02243 +- 0.00068", "0.00603 +- 0.00057", "= 0.648"):
        assert piece in out


def test_rare_tail_formula():
    m = load("rare_tail")
    assert m.tail(m.T) == pytest.approx(1e-6, rel=1e-9)
    expected = {0.0: 1.0, 2.0: 2.543e3, 4.0: 1.220e5, 5.0: 1.845e5, 6.0: 8.843e4, 8.0: 1.076e3, 10.0: 0.2544}
    for a, value in expected.items():
        assert m.factor(a) == pytest.approx(value, rel=1e-3)
    assert m.factor(m.T) == pytest.approx(1.856e5, rel=1e-3)
    assert 1e8 / m.factor(m.T) == pytest.approx(540, abs=2)


def test_second_moment_by_quadrature():
    m = load("rare_tail")
    x = np.linspace(m.T, m.T + 12, 400_001)
    phi = np.exp(-0.5 * x ** 2) / math.sqrt(2 * math.pi)
    for a in (2.0, m.T):
        q = np.exp(-0.5 * (x - a) ** 2) / math.sqrt(2 * math.pi)
        assert np.trapezoid(phi ** 2 / q, x) == pytest.approx(m.second_moment(a), rel=1e-6)


@pytest.mark.reference
def test_rare_tail_digits(capsys):
    out = run("rare_tail", capsys)
    assert "best shift on a fine grid: 4.855" in out
    for piece in ("1.001        0.024                  0.023                     0.023",
                  "0.078        0.470                 19.826                     0.001",
                  "1.000        0.012                    nan                     0.011"):
        assert piece in out


def test_interview_numbers():
    assert math.sqrt(0.72 * 0.28 / 1000) == pytest.approx(0.0142, abs=5e-5)
    assert math.sqrt(2) * 0.0142 == pytest.approx(0.020, abs=5e-4)
    assert (1 - 3 / 100_000) ** 100_000 == pytest.approx(math.exp(-3), rel=1e-3)
