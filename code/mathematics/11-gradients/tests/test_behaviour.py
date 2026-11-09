"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth11_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_num_grad_on_sum_of_squares():
    m = load_path("s02_num_grad")
    assert np.allclose(m.num_grad(lambda v: (v ** 2).sum(), np.arange(1.0, 6.0)), [2, 4, 6, 8, 10])


def test_num_grad_does_not_change_its_input():
    m = load_path("s02_num_grad")
    x = np.arange(1.0, 6.0)
    kept = x.copy()
    m.num_grad(lambda v: (v ** 2).sum(), x)
    assert np.array_equal(x, kept)


def test_aliasing_gives_zero():
    m = load_path("s03_aliasing")
    assert np.array_equal(m.bad_grad(m.f, np.arange(1.0, 6.0)), np.zeros(5))


def test_half_alias_mutant_gives_half():
    bad = mutated("s03_aliasing", "down = x\n", "down = x.copy()\n")
    x = np.arange(1.0, 6.0)
    assert np.allclose(bad["bad_grad"](bad["f"], x), [1, 2, 3, 4, 5], atol=1e-3)
    assert np.allclose(x, np.arange(1.0, 6.0) + 1e-5)


def test_integer_input():
    m = load_path("s04_integers")
    assert np.allclose(m.num_grad(m.f, np.array([1, 2])), [50000.0, 150000.0])
    assert np.allclose(m.num_grad(m.f, np.array([1.0, 2.0])), [2, 4])


def test_additive_error_is_second_order():
    m = load_path("s06_additive")
    v = np.array([1.0, 2.0])
    d = np.array([0.01, 0.005])
    a = abs(m.f(v + d) - m.f(v) - m.grad(v) @ d)
    b = abs(m.f(v + d / 2) - m.f(v) - m.grad(v) @ d / 2)
    assert a / b == pytest.approx(4, rel=0.05)


def test_directional_slope():
    m = load_path("s07_directions")
    u = np.array([0.6, 0.8])
    assert (m.f(m.v + 1e-5 * u) - m.f(m.v - 1e-5 * u)) / 2e-5 == pytest.approx(m.g @ u, abs=1e-8)


def test_nothing_beats_the_gradient():
    m = load_path("s08_fastest")
    assert m.beaten == 0
    assert max(m.slopes) <= m.best_slope


def test_level_set_perpendicular():
    m = load_path("s09_level_sets")
    t = 1.7
    v = np.array([2 * np.cos(t), np.sqrt(2) * np.sin(t)])
    assert m.grad(v) @ np.array([-2 * np.sin(t), np.sqrt(2) * np.cos(t)]) == pytest.approx(0, abs=1e-12)


def test_sign():
    m = load_path("s10_steps")
    v = np.array([2.0, 1.0])
    assert m.f(v + 0.1 * m.grad(v)) > m.f(v) > m.f(v - 0.1 * m.grad(v))


def test_units_move_the_direction():
    m = load_path("s11_units")
    assert m.angle(m.g1) == 45.0
    assert m.angle(m.back) == 90.0


def test_additive_failure():
    m = load_path("s12_no_rule")
    assert m.f(1e-6, 1e-6) == pytest.approx(0.5)
    assert m.f(1e-6, 0.0) == 0.0


def test_loss_gradient_and_bill():
    m = load_path("s13_loss")
    p = np.array([0.3, -0.2])
    assert np.allclose(m.grad(p), m.num_grad(m.loss, p), atol=1e-8)
    counted = m.Counted(lambda v: (v ** 2).sum())
    m.num_grad(counted, np.ones(7))
    assert counted.calls == 14


def test_loss_gradient_mutant_fails():
    bad = mutated("s13_loss", "2 * (e * xs).mean()", "(e * xs).mean()")
    p = np.array([0.3, -0.2])
    assert not np.allclose(bad["grad"](p), bad["num_grad"](bad["loss"], p), atol=1e-6)
