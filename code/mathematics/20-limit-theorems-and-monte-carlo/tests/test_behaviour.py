"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth20_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_running_mean_settles():
    m = load("s01_running")
    assert abs(m.running[-1] - 0.5) < 0.002


def test_root_n_slope():
    m = load("s02_root_n")
    assert m.slope == pytest.approx(-0.5, abs=0.03)
    assert m.errors == pytest.approx(0.5 / np.sqrt(m.sizes), rel=0.1)


def test_chebyshev_holds_and_is_loose():
    rng = np.random.default_rng(0)
    for n in (25, 100, 400):
        actual = (np.abs(rng.binomial(n, 0.5, size=200_000) / n - 0.5) >= 0.1).mean()
        assert actual <= 0.25 / (n * 0.01)
    assert actual < 0.001


def test_cauchy_does_not_settle():
    m = load("s04_cauchy")
    assert abs(m.normal.mean()) < 0.01
    assert abs(m.cauchy[:100_000].mean() - m.cauchy[:10_000].mean()) > 0.5
    assert abs(np.median(m.cauchy)) < 0.01


def test_clt_fractions_close_at_thirty_uniforms():
    rng = np.random.default_rng(0)
    z = (rng.random((200_000, 30)).sum(axis=1) - 15) / np.sqrt(30 / 12)
    assert (np.abs(z) < 1).mean() == pytest.approx(0.6827, abs=0.005)


def test_skew_coverage_rises():
    rng = np.random.default_rng(0)
    cover = []
    for n in (5, 1_000):
        x = rng.exponential(1.0, size=(4_000, n))
        mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / np.sqrt(n)
        cover.append(((mean - 1.96 * se <= 1) & (1 <= mean + 1.96 * se)).mean())
    assert cover[0] < 0.85 < 0.93 < cover[1]


def test_quarter_circle_within_three_se():
    rng = np.random.default_rng(0)
    inside = (rng.random((100_000, 2)) ** 2).sum(axis=1) <= 1
    assert abs(inside.mean() - math.pi / 4) < 3 * inside.std() / math.sqrt(inside.size)


def test_ball_exact_and_grid():
    m = load("s08_ball")
    assert m.exact(2) == pytest.approx(math.pi)
    assert m.exact(3) == pytest.approx(4 / 3 * math.pi)
    assert m.grid(10, 4) == pytest.approx(1.0)
    assert abs(m.grid(2, 1_000) - math.pi) < 1e-3


def test_rare_event_truth():
    m = load("s09_rare")
    assert m.truth == pytest.approx(3.167e-5, rel=1e-3)


def test_shift_is_close():
    m = load("s10_shift")
    assert m.values.mean() == pytest.approx(m.truth, rel=0.03)


def test_mutant_unweighted_shift_is_wrong():
    m = mutated("s10_shift", "values = (x > 4) * weights", "values = (x > 4) * 1.0")
    assert m["values"].mean() > 0.4


def test_narrow_proposals_mislead():
    m = load("s12_ess")
    value, se, w = m.estimate(0.3)
    assert value < 0.8
    assert m.ess(w) < 0.02 * m.n
    value, se, w = m.estimate(2.0)
    assert value == pytest.approx(1, abs=0.01)
    assert m.ess(w) > 0.5 * m.n


def test_self_normalised_bias_falls():
    rng = np.random.default_rng(0)
    biases = []
    for n in (5, 100):
        x = rng.normal(0.0, 2.0, size=(20_000, n))
        w = np.exp(-0.5 * x ** 2 + 0.5 * (x / 2) ** 2)
        biases.append(((w * x ** 2).sum(axis=1) / w.sum(axis=1)).mean() - 1)
    assert biases[0] > 0.1
    assert 0 < biases[1] < 0.02


@pytest.mark.reference
def test_coverage_digits():
    out = (CH / "outputs" / "s14_coverage.txt").read_text()
    assert "covered 0.946" in out and "covered 0.166" in out
