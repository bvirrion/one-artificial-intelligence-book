"""What the chapter claims, run from its steps, with mutants."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

CH = Path(__file__).resolve().parents[1]
STEPS = CH / "steps"


def load_path(name):
    spec = importlib.util.spec_from_file_location(f"mth14_{name}", STEPS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mutated(step, old, new):
    source = (STEPS / f"{step}.py").read_text(encoding="utf8")
    assert old in source
    scope = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), step, "exec"), scope)
    return scope


def test_parabolas_share_a_slope_and_part_ways():
    m = load_path("s01_two_parabolas")
    assert m.run(1.0, 0.0)[-1] == pytest.approx(1 / 64)
    assert abs(m.run(10.0, 0.9)[-1] - 0.9) > 100


def test_second_difference():
    m = load_path("s02_second_derivative")
    import math
    assert m.second(math.sin, 1.0, 1e-4) == pytest.approx(-math.sin(1.0), abs=1e-7)
    assert abs(m.second(math.sin, 1.0, 1e-8) + math.sin(1.0)) > 0.01


def test_taylor_orders():
    m = load_path("s03_taylor")
    import math
    for order, fall in ((1, 4), (2, 8), (3, 16)):
        a = abs(math.exp(0.02) - m.taylor_exp(0.02, order))
        b = abs(math.exp(0.01) - m.taylor_exp(0.01, order))
        assert a / b == pytest.approx(fall, rel=0.05)


def test_hessian_symmetric_and_correct():
    m = load_path("s04_num_hess")
    v = np.array([0.7, -1.2])
    H = m.num_hess(m.grad, v)
    assert np.allclose(H, H.T, atol=1e-8)
    assert np.allclose(H, [[2 * v[1], 2 * v[0]], [2 * v[0], -np.sin(v[1])]], atol=1e-7)


def test_quadratic_model_is_third_order():
    m = load_path("s05_quadratic_model")
    v = np.array([1.0, 2.0])
    g, H = m.grad(v), m.num_hess(m.grad, v)

    def err(s):
        d = np.array([s, -s / 2])
        return abs(m.f(v + d) - m.f(v) - g @ d - 0.5 * d @ H @ d)

    assert err(0.02) / err(0.01) == pytest.approx(8, rel=0.05)


def test_curvature_along_eigenvectors_and_range():
    m = load_path("s06_curvature_along")
    assert m.values[0] == pytest.approx(min(m.curvatures), abs=1e-3)
    assert m.values[1] == pytest.approx(max(m.curvatures), abs=1e-3)
    assert m.vectors[:, 1] @ m.H @ m.vectors[:, 1] == pytest.approx(m.values[1])


def test_classify():
    m = load_path("s07_classify")
    assert m.classify(np.diag([2.0, 4.0]))[1] == "minimum"
    assert m.classify(np.diag([-2.0, -4.0]))[1] == "maximum"
    assert m.classify(np.diag([2.0, -4.0]))[1] == "saddle"
    assert m.classify(np.zeros((2, 2)))[1] == "the test says nothing"


def test_saddle_stops_early_then_escapes():
    m = load_path("s08_saddle")
    assert m.stopped
    assert m.f(m.v) < 1e-9
    assert np.linalg.norm(m.grad(np.array([0.0, 0.0]))) == 0
    assert m.f(np.array([0.0, 0.0])) == 1


def test_regimes():
    m = load_path("s09_regimes")
    assert m.run(0.5)[1] == 0
    assert abs(m.run(1.0)[8]) == 1
    assert abs(m.run(1.1)[8]) > 4
    assert abs(m.run(0.8)[8]) < 0.1


def test_two_curvatures():
    m = load_path("s10_two_curvatures")
    assert m.steps_to_reach(0.021)[0] is None
    assert m.steps_to_reach(0.019)[0] == 361
    assert m.steps_to_reach(0.0199)[0] > 361


def test_newton_one_step():
    m = load_path("s11_newton")
    assert np.linalg.norm(m.grad(m.x)) < 1e-12


def test_newton_mutant_takes_more():
    bad = mutated("s11_newton", "x = x - np.linalg.solve(H, grad(x))", "x = x - 0.5 * np.linalg.solve(H, grad(x))")
    assert np.linalg.norm(bad["grad"](bad["x"])) > 1


def test_newton_finds_the_flat_point_it_starts_near():
    m = load_path("s12_newton_climbs")
    assert abs(m.x) < 1e-6
    assert np.linalg.norm(m.v) < 1e-9
    assert np.linalg.eigvalsh(m.hess(m.v))[0] < 0


def test_hvp():
    m = load_path("s13_hvp")
    assert np.allclose(m.hvp(m.w, m.v), m.H @ m.v, atol=1e-7)


def test_hvp_sign_mutant_fails():
    bad = mutated("s13_hvp", "(grad(w + h * v) - grad(w - h * v))", "(grad(w + h * v) + grad(w - h * v))")
    assert not np.allclose(bad["hvp"](bad["w"], bad["v"]), bad["H"] @ bad["v"], atol=1)


@pytest.mark.reference
def test_top_curvature():
    m = load_path("s14_top_curvature")
    assert m.top == pytest.approx(m.exact, rel=1e-3)
    assert m.run(1.9 / m.top) < m.start
    assert m.run(2.2 / m.top) > 1e6 * m.start
