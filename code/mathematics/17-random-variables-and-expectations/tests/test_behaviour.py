"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load(name):
    spec = importlib.util.spec_from_file_location(f"mth17_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_exact_pmf_adds_to_one():
    m = load("s01_function")
    assert sum(m.exact.values()) == 1
    assert float(m.exact[7]) == pytest.approx(1 / 6)


def test_sampled_pmf_is_close():
    m = load("s01_function")
    for value in range(2, 13):
        assert abs(m.counts[value] / m.total.size - float(m.exact[value])) < 0.002


def test_weighted_sum_is_seven():
    assert load("s02_expectation").values @ load("s02_expectation").probabilities == pytest.approx(7)


def test_linearity_holds_to_rounding_for_a_dependent_pair():
    m = load("s03_linearity")
    assert (m.x + m.y).mean() == pytest.approx(m.x.mean() + m.y.mean(), abs=1e-9)


def test_product_factors_only_when_independent():
    m = load("s04_product")
    assert abs((m.x * m.z).mean() - m.x.mean() * m.z.mean()) < 0.03
    assert (m.x * m.x).mean() - m.x.mean() ** 2 == pytest.approx(35 / 12, abs=0.02)
    assert abs((m.a * m.b).mean()) < 0.01


def test_mutant_partner_is_the_variable_itself_breaks_factoring():
    m = mutated("s04_product", 'z = rng.integers(1, 7, size=1_000_000).astype(float)', "z = x")
    assert (m["x"] * m["z"]).mean() - m["x"].mean() * m["z"].mean() > 2.5


def test_the_two_reports_disagree():
    m = load("s05_ratios")
    assert (m.after / m.before).mean() == pytest.approx(1.25)
    assert m.after.mean() / m.before.mean() == pytest.approx(1.0)


def test_curving_up_keeps_the_mean_above():
    m = load("s05_ratios")
    assert (1 / m.x).mean() > 1 / m.x.mean()
    assert (m.x ** 2).mean() > m.x.mean() ** 2


def test_variance_shortcut_equals_definition():
    m = load("s06_variance")
    assert m.definition == pytest.approx(m.shortcut, abs=1e-9)
    assert m.definition == pytest.approx(35 / 12, abs=0.02)


def test_ddof_defaults_differ():
    m = load("s06_variance")
    assert m.small.var() == pytest.approx(1.25)
    assert m.small.var(ddof=1) == pytest.approx(5 / 3)
    assert m.torch.from_numpy(m.small).var().item() == pytest.approx(5 / 3)


def test_variance_of_a_sum_needs_the_covariance():
    m = load("s07_covariance")
    assert (m.x + m.y).var() == pytest.approx(m.x.var() + m.y.var() + 2 * m.cov, abs=1e-9)
    assert m.cov == pytest.approx(0.8, abs=0.01)
    assert (m.x + m.z).var() == pytest.approx(2, abs=0.02)


def test_mutant_dropping_the_covariance_misses_it():
    m = load("s07_covariance")
    assert abs((m.x + m.y).var() - (m.x.var() + m.y.var())) > 1


def test_dot_product_variance_is_d():
    m = load("s07_covariance")
    assert m.dots.var() == pytest.approx(m.d, rel=0.03)
    assert abs(m.dots.mean()) < 0.2


def test_binomial_mean_and_variance():
    m = load("s08_binomial")
    assert m.counts.mean() == pytest.approx(6, abs=0.03)
    assert m.counts.var() == pytest.approx(4.2, abs=0.05)


def test_sampling_is_right_less_often_than_the_top():
    m = load("s09_categorical")
    assert m.p @ m.p == pytest.approx(0.46)
    assert m.p @ m.p < m.p.max()
    assert np.abs(np.bincount(m.drawn) / m.drawn.size - m.p).max() < 0.002


def test_poisson_limit_gap_shrinks():
    m = load("s10_poisson")
    assert m.gap < 1e-4
    assert sum(m.limit) == pytest.approx(1)
    assert m.sample.var() == pytest.approx(m.sample.mean(), abs=0.02)


def test_waits_make_a_poisson_count():
    m = load("s11_waiting")
    assert m.counts.mean() == pytest.approx(3, abs=0.03)
    assert m.counts.var() == pytest.approx(3, abs=0.05)
    assert m.counts.max() < 40


def test_memorylessness_within_noise():
    m = load("s11_waiting")
    tail = (m.w > 0.5).mean()
    again = (m.w[m.w > 0.5] > 1.0).mean()
    assert tail == pytest.approx(np.exp(-1.5), abs=0.002)
    assert again == pytest.approx(tail, abs=0.002)


def test_mutant_uniform_waits_have_a_memory():
    source = (STEPS / "s11_waiting.py").read_text(encoding="utf8")
    old = "rng.exponential(1 / rate, size=(100_000, 40))"
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, "rng.uniform(0, 2 / rate, size=(100_000, 40))"), "m", "exec"), scope)
    assert (scope["w"][scope["w"] > 0.5] > 1.0).mean() == 0


def test_density_heights_are_not_probabilities():
    m = load("s12_density")
    assert m.heights.sum() == pytest.approx(50, abs=0.01)
    assert (m.heights * np.diff(m.edges)).sum() == pytest.approx(1)
    assert m.heights[0] > 9
    assert (m.x < m.edges[1]).mean() == pytest.approx(0.2, abs=0.002)


def test_heavy_tail_has_a_row_holding_a_share():
    m = load("s13_heavy_tail")
    assert m.wild.max() / m.wild.sum() > 0.01
    assert m.normal.max() / m.normal.sum() < 1e-4
    assert m.normal.mean() == pytest.approx(1, abs=0.01)
    assert abs(m.wild[:10_000].mean() - m.wild[:100_000].mean()) > 5


def test_inverse_cdf_matches():
    m = load("s14_inverse")
    assert m.waits.mean() == pytest.approx(1 / 3, abs=0.002)
    assert (m.waits > 0.5).mean() == pytest.approx(np.exp(-1.5), abs=0.002)
    assert np.abs(np.bincount(m.drawn) / m.drawn.size - m.p).max() < 0.002


def test_mutant_wrong_rate_in_inverse_is_seen():
    m = mutated("s14_inverse", "waits = -np.log(1 - u) / rate", "waits = -np.log(1 - u) * rate")
    assert m["waits"].mean() > 2
