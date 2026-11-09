"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth19_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_population_matches_the_rule():
    m = load("s01_population")
    share = (m.positive & m.ill).sum() / m.positive.sum()
    assert share == pytest.approx(load("s02_rule").posterior, abs=0.01)


def test_rule_value():
    assert load("s02_rule").posterior == pytest.approx(0.0902, abs=5e-5)


def test_swap_crosses_half_at_one_percent():
    p = 0.01
    assert 0.99 * p / (0.99 * p + 0.01 * (1 - p)) == pytest.approx(0.5)


def test_odds_form_equals_rule():
    m = load("s04_odds")
    assert m.posterior_odds / (1 + m.posterior_odds) == pytest.approx(load("s02_rule").posterior)


def test_second_independent_test():
    m = load("s05_second_test")
    assert (m.both & m.ill).mean() / m.both.mean() == pytest.approx(0.9075, abs=0.02)


def test_shared_errors_break_the_product():
    m = load("s06_shared_errors")
    assert m.first[m.healthy].mean() == pytest.approx(0.01, abs=0.0005)
    assert m.second[m.healthy & m.first].mean() > 0.7
    assert (m.both & m.ill).sum() / m.both.sum() < 0.2


def test_mutant_without_the_trait_is_independent():
    m = mutated("s06_shared_errors", "trait = rng.random(n) < 0.008", "trait = rng.random(n) < 0.0")
    s = m["second"][m["healthy"] & m["first"]].mean()
    assert s < 0.01


def test_grid_posterior():
    m = load("s07_grid")
    assert (m.p * m.posterior).sum() == pytest.approx(8 / 12, abs=1e-3)
    assert m.p[m.posterior.argmax()] == pytest.approx(0.7)


def test_order_does_not_matter():
    m = load("s08_order")
    assert np.abs(m.forward - m.at_once).max() < 1e-12
    assert np.abs(m.backward - m.at_once).max() < 1e-12


def test_zero_prior_never_moves():
    m = load("s09_zero_prior")
    assert m.post[m.p > 0.5].sum() == 0
    assert m.p[m.post.argmax()] == pytest.approx(0.5)


def test_mutant_small_prior_does_move():
    m = mutated("s09_zero_prior", "np.where(p <= 0.5, 1.0, 0.0)", "np.where(p <= 0.5, 1.0, 1e-9)")
    assert m["post"][m["p"] > 0.5].sum() > 0.99


def test_beta_conjugacy():
    m = load("s10_beta")
    assert np.abs(m.grid - m.closed).max() < 1e-10


def test_pseudo_counts():
    m = load("s11_pseudo")
    h = int(m.flips[:100].sum())
    assert h == 70
    assert (50 + h) / 200 == pytest.approx(0.6)


def test_predictive_beats_plug_in():
    m = load("s13_predictive")
    assert np.isinf(m.loss_plug.mean())
    assert m.loss_laplace.mean() < 0.7
    assert m.nxt[m.heads == 3].mean() == pytest.approx(0.8, abs=0.005)


def test_underflow_and_logs():
    m = load("s14_underflow")
    assert m.likelihood.max() == 0.0
    assert (m.p * m.posterior).sum() == pytest.approx(m.heads / m.flips.size, abs=0.01)


def test_credible_coverage():
    m = load("s15_credible")
    assert m.covered.mean() == pytest.approx(0.95, abs=0.005)
