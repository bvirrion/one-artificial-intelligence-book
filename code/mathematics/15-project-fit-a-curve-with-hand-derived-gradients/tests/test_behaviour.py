"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
import runpy
from pathlib import Path

import numpy as np
import pytest
from lab.gradcheck import check_grad, numeric_grad

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth15_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_data_is_the_generated_series():
    m = load_path("s01_data")
    assert m.t.size == 720
    assert m.y[0] == pytest.approx(304.9, abs=0.05)


def test_hand_gradient_against_differences():
    m = load_path("s06_check")
    for p in np.random.default_rng(7).normal(size=(3, 5)):
        assert np.abs(m.grad(p) - m.num_grad(m.loss, p)).max() < 1e-6


@pytest.mark.parametrize("old,new", [
    ("(e * T).mean()", "-(e * T).mean()"),
    ("(e * T ** 2).mean()", "(e * T).mean()"),
    ("(e * s).mean()", "(e * co).mean()"),
    ("(e * A * co).mean()", "-(e * A * co).mean()"),
])
def test_gradient_mutants_are_caught(old, new):
    bad = mutated("s06_check", old, new)
    p = np.random.default_rng(7).normal(size=5)
    assert np.abs(bad["grad"](p) - bad["num_grad"](bad["loss"], p)).max() > 1e-6


def test_raw_scale_explodes():
    m = load_path("s07_raw")
    assert 2 * (m.t ** 4).mean() > 1e13
    assert not m.loss(m.p) < 1e100


def test_rescaled_limit():
    m = load_path("s08_rescale")
    assert 2 / m.top == pytest.approx(0.0596, abs=0.001)


@pytest.mark.reference
def test_fit_recovers_the_truth():
    m = load_path("s10_read")
    assert m.A == pytest.approx(0.3, abs=0.002)
    assert m.phi % (2 * np.pi) == pytest.approx(1.0, abs=0.01)
    assert m.loss(m.p) == pytest.approx(0.00086, abs=1e-5)


@pytest.mark.reference
def test_wrong_sign_trains_and_loses_the_amplitude():
    m = load_path("s12_final_loss")
    assert m.start_loss / m.loss(m.bad) > 100
    assert 10 * m.bad[3] < 0.02
    assert 10 * m.good[3] == pytest.approx(3, abs=0.02)


def test_check_names_the_wrong_entry():
    m = load_path("s13_check_names")
    assert m.gap.argmax() == 4
    assert np.sort(m.gap)[-2] < 1e-6


@pytest.mark.reference
def test_all_five_flips_are_caught():
    m = load_path("s14_mutants")
    for i in range(5):
        wrong = m.flipped(i)
        for p in m.points:
            assert np.abs(wrong(p) - m.num_grad(m.loss, p)).max() > 1e-6


@pytest.mark.reference
def test_holdout():
    m = load_path("s15_holdout")
    assert m.on(~m.TRAIN, m.fitted) < m.on(~m.TRAIN, m.trend) / 10


@pytest.mark.reference
def test_reference_loss():
    m = load_path("s16_reference")
    assert m.loss(m.p) / m.loss(m.result.x) == pytest.approx(1, abs=0.01)
    assert m.loss(m.twin) == pytest.approx(m.loss(m.result.x))


def test_lab_numeric_grad_is_float64_and_leaves_its_input():
    x = np.array([1.0, 2.0], dtype=np.float32)
    kept = x.copy()
    g = numeric_grad(lambda v: (v ** 2).sum(), x)
    assert g.dtype == np.float64
    assert np.allclose(g, [2, 4], atol=1e-6)
    assert np.array_equal(x, kept)


def test_lab_numeric_grad_on_a_matrix():
    w = np.arange(6.0).reshape(2, 3)
    assert np.allclose(numeric_grad(lambda v: (v ** 2).sum(), w), 2 * w, atol=1e-6)


def test_lab_check_grad_passes_and_returns_the_gap():
    assert check_grad(lambda v: (v ** 2).sum(), lambda v: 2 * v, np.array([1.0, -3.0])) < 1e-6


def test_lab_check_grad_names_the_entry():
    with pytest.raises(AssertionError, match="gradient entry y"):
        check_grad(lambda v: (v ** 2).sum(), lambda v: 2 * v * np.array([1, -1]), np.array([1.0, 2.0]), names=["x", "y"])


def test_lab_check_grad_refuses_a_wrong_shape():
    with pytest.raises(AssertionError, match="shape"):
        check_grad(lambda v: (v ** 2).sum(), lambda v: (2 * v)[:1], np.array([1.0, 2.0]))


def test_lab_check_step_fails_loudly():
    with pytest.raises(AssertionError, match="gradient entry phi"):
        runpy.run_path(str(STEPS / "s17_lab.py"), run_name="__main__")
