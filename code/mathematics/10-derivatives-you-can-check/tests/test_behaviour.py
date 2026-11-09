"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth10_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_forward_gap_is_h():
    m = load_path("s02_forward")
    assert m.forward_diff(m.f, 3.0, 0.5) - 6 == pytest.approx(0.5)


def test_central_falls_by_100():
    m = load_path("s03_central")
    a = abs(m.central_diff(math.sin, 1.0, 1e-2) - math.cos(1.0))
    b = abs(m.central_diff(math.sin, 1.0, 1e-3) - math.cos(1.0))
    assert a / b == pytest.approx(100, rel=0.01)


def test_central_mutant_without_the_two_is_wrong():
    bad = mutated("s03_central", "/ (2 * h)", "/ h")
    assert abs(bad["central_diff"](math.sin, 1.0, 1e-3) - math.cos(1.0)) > 0.5


def test_v_shape():
    m = load_path("s04_v_curve")
    error = lambda h: abs(m.central_diff(math.sin, 1.0, h) - math.cos(1.0))  # noqa: E731
    assert error(1e-5) < error(1e-1)
    assert error(1e-5) < error(1e-13)


def test_tiny_nudge_gives_zero():
    assert (math.sin(1.0 + 1e-20) - math.sin(1.0 - 1e-20)) / 2e-20 == 0.0
    assert 1.0 + 1e-16 == 1.0 and 1.0 - 1e-16 != 1.0


def test_scale_of_best_h():
    m = load_path("s06_why")
    assert m.best_h_measured(1e6) / m.best_h_measured(1.0) > 1e5


def test_check_accepts_and_rejects():
    m = load_path("s09_wrong_rule")
    f, df = m.cases["wrong"]
    assert not m.check(f, df, 1.3)[0]
    f, df = m.cases["product"]
    assert m.check(f, df, 1.3)[0]


def test_lying_points():
    m = load_path("s10_lying_check")
    assert m.check(m.f, m.wrong, 1.0)[0]
    assert m.check(m.f, m.wrong, 0.0)[0]
    assert not m.check(m.f, m.wrong, 1.3)[0]


def test_kink_differences():
    m = load_path("s11_abs")
    assert m.forward_diff(abs, 0.0, 1e-3) == 1
    assert m.backward_diff(abs, 0.0, 1e-3) == -1
    assert m.central_diff(abs, 0.0, 1e-3) == 0


def test_torch_convention():
    m = load_path("s12_kink")
    assert m.x.grad.tolist() == [0.0, 0.0, 1.0]
    assert (m.samples == 0).sum() == 0


def test_float32_failure_and_repair():
    rng = np.random.default_rng(0)
    xs = rng.uniform(0.5, 3.0, size=1000).astype(np.float32)
    exact = np.cos(xs.astype(np.float64))

    def median_error(h):
        h32 = np.float32(h)
        return np.median(np.abs(((np.sin(xs + h32) - np.sin(xs - h32)) / (2 * h32)).astype(np.float64) - exact))

    assert median_error(1e-6) > 100 * median_error(5e-3)


def test_sympy_agrees():
    m = load_path("s14_sympy")
    assert m.df(1.3) == pytest.approx((m.f(1.3 + 1e-5) - m.f(1.3 - 1e-5)) / 2e-5, abs=1e-9)
