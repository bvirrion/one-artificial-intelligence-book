"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth21_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_likelihood_peaks_at_frequency():
    m = load("s01_grid")
    assert m.p[np.argmax(m.likelihood)] == pytest.approx(0.7)
    assert m.likelihood.sum() * (m.p[1] - m.p[0]) < 0.01


def test_product_underflows_and_log_does_not():
    m = load("s02_log")
    assert m.likelihood.max() == 0.0
    assert m.p[np.argmax(m.log_likelihood)] == pytest.approx(0.7)


def test_gaussian_mle_matches_formulas():
    m = load("s03_gaussian")
    assert m.mu == pytest.approx(m.x.mean(), abs=1e-4)
    assert m.sigma ** 2 == pytest.approx(np.var(m.x), rel=1e-4)


def test_variance_bias_factor():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(100_000, 5))
    assert np.var(x, axis=1).mean() == pytest.approx(0.8, abs=0.01)
    assert np.var(x, axis=1, ddof=1).mean() == pytest.approx(1.0, abs=0.01)


def test_unseen_face_gets_zero():
    m = load("s05_zero")
    assert m.counts[5] == 0 and m.mle[5] == 0
    assert (m.test == 5).any()


def test_add_one_is_finite_and_normalised():
    m = load("s06_map")
    assert m.add_one.min() > 0
    assert m.add_one.sum() == pytest.approx(1.0)
    assert np.isfinite(np.log(m.add_one[m.test]).sum())


def test_mutant_add_zero_is_infinite():
    m = mutated("s06_map", "(counts + 1) / (counts.sum() + 6)", "(counts + 0) / (counts.sum() + 0)")
    with np.errstate(divide="ignore"):
        assert np.log(m["add_one"][m["test"]]).sum() == -np.inf


def test_least_squares_is_maximum_likelihood():
    m = load("s07_least_squares")
    assert m.ml[:2] == pytest.approx(m.ls, abs=1e-4)
    assert math.exp(m.ml[2]) == pytest.approx(math.sqrt(m.rss[0] / m.x.size), rel=1e-3)


def test_slope_spread_matches_formula():
    m = load("s08_sampling")
    assert m.slopes.std() == pytest.approx(0.3 / np.sqrt(((m.x - m.x.mean()) ** 2).sum()), rel=0.03)


def test_t_restores_coverage_at_n_3():
    from scipy.stats import t

    rng = np.random.default_rng(0)
    x = rng.normal(size=(50_000, 3))
    se = x.std(axis=1, ddof=1) / np.sqrt(3)
    error = np.abs(x.mean(axis=1))
    assert (error <= 1.96 * se).mean() < 0.85
    assert (error <= t.ppf(0.975, 2) * se).mean() == pytest.approx(0.95, abs=0.005)


def test_mutant_z_factor_undercovers():
    m = mutated("s10_t", "factor = t.ppf(0.975, n - 1)", "factor = 1.96")
    assert m["n"] == 3
    assert (m["error"] <= m["factor"] * m["se"]).mean() < 0.85


def test_bootstrap_median_close():
    m = load("s12_bootstrap")
    assert m.medians.std() == pytest.approx(m.repeats.std(), rel=0.15)


def test_bootstrap_maximum_spike():
    m = load("s14_maximum")
    assert m.covered == 0
    assert np.mean(m.ties) == pytest.approx(1 - (1 - 1 / 50) ** 50, abs=0.005)


def test_blocks_beat_independent_resampling():
    m = load("s15_dependent")
    assert m.plain / 500 < 0.6 < 0.75 < m.blocks / 500
