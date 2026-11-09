"""What the chapter claims, run from its steps, with mutants the checks must catch."""
import contextlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))


def load(step):
    spec = importlib.util.spec_from_file_location(step, STEPS / f"{step}.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    return module


UPD = load("s01_update")
ANG = load("s02_angles")
LSQ = load("s06_least_squares")
PEO = load("s07_units")
COR = load("s09_correlated")
ROS = load("s11_rosenbrock")


def random_quadratic(k, d=5, seed=0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return q @ np.diag(np.linspace(1.0, k, d)) @ q.T


def shrink(h, rate, start, steps=300):
    path = UPD.descend(lambda v: h @ v, start, rate, steps)
    norms = np.linalg.norm(path, axis=1)
    return (norms[-1] / norms[-101]) ** (1 / 100)


@pytest.mark.parametrize("k", [10.0, 100.0])
def test_rate_of_the_proposition(k):
    h = random_quadratic(k)
    start = np.ones(5)
    assert shrink(h, 2 / (1 + k), start) == pytest.approx((k - 1) / (k + 1), rel=1e-6)
    # mutant: the rate 1/L is slower, 1 - 1/k, and the check tells them apart
    assert shrink(h, 1 / k, start) == pytest.approx(1 - 1 / k, rel=1e-6)
    assert 1 - 1 / k > (k - 1) / (k + 1) + 1e-3


def test_threshold_two_over_l():
    f, grad = UPD.bowl(10)
    below = f(UPD.descend(grad, [1.0, 1.0], 0.95 * 2 / 10, 500))
    above = f(UPD.descend(grad, [1.0, 1.0], 1.05 * 2 / 10, 500))
    assert below[-1] < 1e-6 * below[0]
    assert above[-1] > above[0]


def test_wrong_sign_climbs():
    f, grad = UPD.bowl(10)
    path = UPD.descend(lambda v: -grad(v), [1.0, 1.0], 0.05, 20)
    assert f(path[-1]) > f(path[0])


def test_exact_line_search_turns_at_right_angles():
    for k in (3.0, 10.0, 50.0):
        assert np.allclose(ANG.angles(ANG.exact_line_search(k, [10.0, 3.0], 6)), 90.0, atol=1e-6)
        _, grad = UPD.bowl(k)
        fixed = UPD.descend(grad, [10.0, 3.0], 2 / (1 + k), 6)
        assert not np.allclose(ANG.angles(fixed), 90.0, atol=1.0)


def test_least_squares_gradient_and_hessian():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    loss, grad, hessian = LSQ.least_squares(x, y)
    w, eps = rng.normal(size=3), 1e-6
    numeric = np.array([(loss(w + eps * e) - loss(w - eps * e)) / (2 * eps) for e in np.eye(3)])
    assert np.allclose(grad(w), numeric, atol=1e-6)
    numeric_h = np.array([(grad(w + eps * e) - grad(w - eps * e)) / (2 * eps) for e in np.eye(3)])
    assert np.allclose(hessian, numeric_h, atol=1e-5)


def test_scaling_keeps_the_fit_and_cuts_k():
    x, y = PEO.people()
    z = np.column_stack([np.ones(len(y)), (x[:, 1:] - x[:, 1:].mean(axis=0)) / x[:, 1:].std(axis=0)])
    raw, scaled = np.linalg.lstsq(x, y, rcond=None)[0], np.linalg.lstsq(z, y, rcond=None)[0]
    assert np.allclose(x @ raw, z @ scaled)
    k = [np.linalg.eigvalsh(LSQ.least_squares(m, y)[2]) for m in (x, z)]
    assert k[0][-1] / k[0][0] > 1e11 and k[1][-1] / k[1][0] < 1.1


def test_correlated_k_formula():
    for rho in (0.5, 0.9, 0.99):
        x, y = COR.correlated(rho=rho)
        r = np.corrcoef(x.T)[0, 1]
        c = np.linalg.eigvalsh(LSQ.least_squares(x, y)[2])
        assert c[-1] / c[0] == pytest.approx((1 + r) / (1 - r), rel=1e-9)


def test_gradient_bound():
    h = random_quadratic(30.0, seed=4)
    mu = np.linalg.eigvalsh(h)[0]
    rng = np.random.default_rng(5)
    for _ in range(100):
        e = rng.normal(size=5)
        assert np.linalg.norm(e) <= np.linalg.norm(h @ e) / mu * (1 + 1e-12)


def test_backtracking_always_decreases():
    v, state = np.array([-1.2, 1.0]), {"rate": 1.0}
    for _ in range(200):
        new, used = ROS.backtracking(v, state)
        assert ROS.f(new) < ROS.f(v) and used >= 1
        v = new


def test_rosenbrock_gradient():
    v, eps = np.array([0.3, -0.7]), 1e-6
    numeric = np.array([(ROS.f(v + eps * e) - ROS.f(v - eps * e)) / (2 * eps) for e in np.eye(2)])
    assert np.allclose(ROS.grad(v), numeric, atol=1e-5)
    assert np.allclose(ROS.grad(np.array([1.0, 1.0])), 0.0)
