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
    spec = importlib.util.spec_from_file_location(f"mth17x_{name}", EX / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def test_die_by_hand():
    faces = np.arange(1, 7)
    assert faces.mean() == 3.5
    assert (faces ** 2).mean() - faces.mean() ** 2 == pytest.approx(35 / 12)


def test_batch_failures():
    assert 10 * 0.3 == pytest.approx(3)
    assert 10 * 0.3 * 0.7 == pytest.approx(2.1)


def test_exponential_rate_two():
    assert math.exp(-2) == pytest.approx(0.1353, abs=5e-5)
    xs = np.linspace(0, 40, 400_001)
    assert np.trapezoid(xs * 2 * np.exp(-2 * xs), xs) == pytest.approx(0.5, abs=1e-6)


def test_cosine_variance():
    variance, spread = load("cosine_variance").measure(100, 20_000)
    assert variance == pytest.approx(100, rel=0.05)
    assert spread == pytest.approx(0.1, rel=0.03)


@pytest.mark.reference
def test_cosine_digits(capsys):
    out = run("cosine_variance", capsys)
    for piece in ("10.1", "0.3173", "99.6", "0.0999", "1016.3", "0.0319"):
        assert piece in out


def test_uncorrelated(capsys):
    out = run("uncorrelated", capsys)
    assert "Cov(x, x^2) 0.0006" in out
    assert "P(y = 0 | x = 0) 1.000" in out
    assert "P(y = 0) 0.3334" in out


def test_mean_variance(capsys):
    out = run("mean_variance", capsys)
    for piece in ("2.9103", "0.7284", "0.1827", "0.0455", "2.9167", "0.7292", "0.1823", "0.0456"):
        assert piece in out


def test_merge(capsys):
    out = run("merge", capsys)
    for piece in ("mean 3.0017", "variance 2.9939", "P(0) 0.0497", "exp(-3) 0.0498", "mean 0.3321", "0.6679"):
        assert piece in out


def test_merge_sum_is_poisson_exactly():
    for n in range(8):
        total = sum(
            math.exp(-1) / math.factorial(k) * math.exp(-2) * 2 ** (n - k) / math.factorial(n - k) for k in range(n + 1)
        )
        assert total == pytest.approx(math.exp(-3) * 3 ** n / math.factorial(n))


@pytest.mark.reference
def test_pareto_digits(capsys):
    out = run("pareto", capsys)
    for piece in ("1.501", "0.762", "0.778", "0.755", "3.008", "2.983", "2.949", "678", "609", "227"):
        assert piece in out
    for piece in ("44.908", "34.544", "45.250"):
        assert piece in out


def test_pareto_sampler_tail():
    rng = np.random.default_rng(0)
    x = load("pareto").sample(3.0, 200_000, rng)
    assert x.min() >= 1
    assert (x > 2).mean() == pytest.approx(2 ** -3, abs=0.003)
    assert x.mean() == pytest.approx(1.5, abs=0.01)
    assert x.var() == pytest.approx(0.75, abs=0.1)


def test_geometric_law():
    m = load("retries")
    assert m.geometric_law(0.01) == pytest.approx((100, 9900))


def test_restart_formula_satisfies_its_recurrence():
    m = load("retries")
    q = 1e-3
    previous = 0.0
    for k in range(1, 300):
        now = m.expected_steps(k, q)
        assert now == pytest.approx(previous + 1 + q * now)
        previous = now


def test_restart_table():
    m = load("retries")
    assert m.expected_steps(1000, 1e-4) == pytest.approx(1051.8, abs=0.05)
    assert m.expected_steps(1000, 1e-3) == pytest.approx(1719.6, abs=0.05)
    assert m.expected_steps(1000, 3e-3) == pytest.approx(6392.1, abs=0.05)
    assert f"{m.expected_steps(100_000, 1e-3):.3g}" == "2.83e+46"


def test_restart_simulation_is_close():
    m = load("retries")
    assert m.simulate(1000, 1e-3, runs=4_000, seed=3) == pytest.approx(1719.6, rel=0.05)


def test_checkpoint_table():
    m = load("retries")
    expected = {1000: 1719.6, 500: 1298.3, 100: 1052.3, 10: 1005.5}
    for k, value in expected.items():
        assert m.with_checkpoints(1000, k, 1e-3) == pytest.approx(value, abs=0.05)


def test_best_interval():
    k, per_step = load("retries").best_interval(10, 1e-3)
    assert k == 135
    assert per_step == pytest.approx(1.1453, abs=5e-5)
    assert (2 * 10 / 1e-3) ** 0.5 == pytest.approx(141.4, abs=0.05)


def test_attempts_for_ninety_nine_percent():
    assert math.log(0.01) / math.log(0.9) == pytest.approx(43.7, abs=0.05)
    assert 0.9 ** 44 <= 0.01 < 0.9 ** 43


def test_tail_of_the_mean():
    assert 0.99 ** 100 == pytest.approx(0.3660, abs=5e-5)
    assert math.exp(-1) == pytest.approx(0.3679, abs=5e-5)
    assert 0.99 ** 0.5 / 0.01 == pytest.approx(99.50, abs=0.005)


def test_interview_quiet():
    assert math.exp(-2) == pytest.approx(0.135, abs=5e-4)
    assert math.exp(-20) == pytest.approx(2e-9, rel=0.1)


def test_interview_sampling():
    assert 0.6 ** 2 + 0.3 ** 2 + 0.1 ** 2 == pytest.approx(0.46)


def test_interview_checkpoint():
    q, length, cost = 0.01, 100, 0.1
    assert math.exp(-q * length) == pytest.approx(0.37, abs=0.005)
    assert (math.exp(q * length) - 1) / q == pytest.approx(172, abs=0.5)
    k = (2 * cost / q) ** 0.5
    assert k == pytest.approx(4.5, abs=0.05)
    assert q * k / 2 + cost / k == pytest.approx(0.045, abs=0.001)
