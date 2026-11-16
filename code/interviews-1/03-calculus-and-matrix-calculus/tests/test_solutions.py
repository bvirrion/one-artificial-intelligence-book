"""Every number printed in the answers to Book 20, chapter 3 (Calculus and Matrix Calculus).

Hand-derived gradients are checked against torch.autograd in float64, and each formula against a second route.
"""

import math
from fractions import Fraction as F

import numpy as np
import pytest
import torch
from scipy.optimize import brentq
from scipy.stats import norm

NONNUMERIC = {}


@pytest.fixture(autouse=True)
def _float64():
    """Float64 for this module only: a module-level setting leaks into every test file collected after it."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def sig(x):
    return 1 / (1 + math.exp(-x))


def grad_of(fn, *xs):
    ts = [torch.tensor(x, requires_grad=True) for x in xs]
    fn(*ts).backward()
    return [t.grad.numpy() for t in ts]


def test_q1():
    x = torch.linspace(-6, 6, 1201, requires_grad=True)
    torch.sigmoid(x).sum().backward()
    s = torch.sigmoid(x.detach())
    assert torch.allclose(x.grad, s * (1 - s))
    assert math.isclose(x.grad.max().item(), 0.25) and abs(x[x.grad.argmax()].item()) < 1e-9
    assert round(sig(4), 4) == 0.9820 and round(sig(4) * (1 - sig(4)), 4) == 0.0177
    assert round(0.25**10 * 1e7, 1) == 9.5
    y = torch.tensor(0.0, requires_grad=True)
    z = y
    for _ in range(10):
        z = torch.sigmoid(z)
    z.backward()
    assert y.grad.item() < 0.25**10
    assert math.isclose(1 - math.tanh(0.0) ** 2, 4 * 0.25)


def test_q2():
    x = torch.linspace(-5, 5, 101, requires_grad=True)
    torch.nn.functional.softplus(x).sum().backward()
    assert torch.allclose(x.grad, torch.sigmoid(x.detach()))
    assert round(math.log(2), 3) == 0.693
    assert round(math.log1p(math.exp(10)), 7) == 10.0000454
    assert round(10 + math.exp(-10), 7) == 10.0000454
    with np.errstate(over="ignore"):
        assert np.log(1 + np.exp(np.float64(1000))) == np.inf
    stable = max(1000.0, 0) + math.log1p(math.exp(-1000.0))
    assert stable == 1000.0
    assert math.isclose(sig(0) * (1 - sig(0)), 0.25)


def test_q3():
    approx = 0.1 - 0.1**2 / 2
    exact = math.log(1.1)
    assert round(exact, 5) == 0.09531
    assert round((exact - approx) * 1e4, 1) == 3.1
    assert round(0.1**3 / 3 * 1e4, 1) == 3.3
    assert math.isclose(0.1**4 / 4, 2.5e-5)
    # error goes like x^3: halving x divides it by about 8
    e1 = math.log1p(0.1) - (0.1 - 0.005)
    e2 = math.log1p(0.05) - (0.05 - 0.05**2 / 2)
    assert 7.5 < e1 / e2 < 8.5
    assert round(math.log(1.1), 4) == 0.0953


def test_q4():
    x = torch.tensor([0.0, -1.0], requires_grad=True)
    torch.nn.functional.gelu(x).sum().backward()
    assert math.isclose(x.grad[0].item(), 0.5)
    assert math.isclose(x.grad[1].item(), norm.cdf(-1) - norm.pdf(-1))
    assert round(x.grad[1].item(), 3) == -0.083
    assert round(norm.cdf(-1), 4) == 0.1587 and round(norm.pdf(-1), 4) == 0.2420
    xmin = brentq(lambda t: norm.cdf(t) + t * norm.pdf(t), -2, -0.1)
    assert round(xmin, 2) == -0.75 and round(xmin * norm.cdf(xmin), 3) == -0.170
    t = np.linspace(0, 4, 400_001)
    slope = norm.cdf(t) + t * norm.pdf(t)
    assert round(slope.max(), 2) == 1.13 and round(t[slope.argmax()], 2) == 1.41


def test_q5():
    (g, _) = grad_of(lambda w, x: (w * x) ** 2 + w, 3.0, 2.0)
    assert g == 25
    assert 2 * (3 * 2) * 2 == 24
    # an "overwriting" backward pass would keep one path only
    assert g - 1 == 24


def test_q6():
    w = torch.tensor(2.0, requires_grad=True)
    h = torch.tensor(1.0)
    for _ in range(3):
        h = w * h
    h.backward()
    assert w.grad.item() == 12
    # per-step contributions, with a copy of w per step
    ws = [torch.tensor(2.0, requires_grad=True) for _ in range(3)]
    h = torch.tensor(1.0)
    for wt in ws:
        h = wt * h
    h.backward()
    assert [wt.grad.item() for wt in ws] == [4, 4, 4]
    assert ws[-1].grad.item() == 4  # truncated to the last step


def test_q7():
    z = torch.zeros(5)
    jac = torch.autograd.functional.jacobian(lambda v: torch.softmax(v, 0), z).numpy()
    assert jac.shape == (5, 5)
    assert np.allclose(np.diag(jac), 0.16) and math.isclose(jac[0, 1], -0.04)
    assert np.allclose(jac.sum(axis=1), 0)
    assert np.linalg.matrix_rank(jac) == 4
    zr = torch.tensor([0.3, -1.0, 2.0, 0.0, 0.5])
    p = torch.softmax(zr, 0).numpy()
    jr = torch.autograd.functional.jacobian(lambda v: torch.softmax(v, 0), zr).numpy()
    assert np.allclose(jr, np.diag(p) - np.outer(p, p))
    v = np.arange(5.0)
    assert np.allclose(jr @ v, p * (v - p @ v))


def test_q8():
    z = torch.tensor([2.0, 1.0, 0.0], requires_grad=True)
    loss = torch.nn.functional.cross_entropy(z[None], torch.tensor([0]))
    loss.backward()
    p = torch.softmax(z.detach(), 0).numpy()
    assert [round(v, 3) for v in p] == [0.665, 0.245, 0.090]
    assert round(math.e**2 + math.e + 1, 3) == 11.107
    assert round(loss.item(), 4) == 0.4076 and round(loss.item(), 3) == 0.408
    assert np.allclose(z.grad.numpy(), p - [1, 0, 0])
    assert [round(v, 3) for v in z.grad.numpy()] == [-0.335, 0.245, 0.090]
    assert abs(z.grad.sum().item()) < 1e-15


def test_q9():
    z = torch.tensor([1000.0, 999.0, 0.0], requires_grad=True)
    lse = torch.logsumexp(z, 0)
    lse.backward()
    assert round(lse.item(), 4) == 1000.3133
    assert torch.allclose(z.grad, torch.softmax(z.detach(), 0))
    assert round(math.log(1 + math.exp(-1)), 4) == 0.3133
    assert 1000 <= lse.item() <= 1000 + math.log(3) and round(1000 + math.log(3), 4) == 1001.0986
    with np.errstate(over="ignore"):
        assert np.exp(np.float64(1000)) == np.inf
    # temperature: tau * LSE(z / tau) tends to the max
    zz = torch.tensor([1.0, 0.5, -2.0])
    assert abs(0.01 * torch.logsumexp(zz / 0.01, 0).item() - 1.0) < 1e-6


def test_q10():
    r = np.random.default_rng(0)
    a, b, w = r.standard_normal(3), r.standard_normal(3), r.standard_normal((3, 3))
    (g,) = grad_of(lambda m: torch.tensor(a) @ m @ torch.tensor(b), w)
    assert np.allclose(g, np.outer(a, b))
    w0 = np.array([[3.0, 1.0], [2.0, 1.0]])
    (g,) = grad_of(lambda m: torch.logdet(m), w0)
    assert np.allclose(g, [[1, -2], [-1, 3]]) and math.isclose(np.linalg.det(w0), 1)
    assert np.allclose(np.linalg.inv(w0), [[1, -1], [-2, 3]])
    w1 = w0.copy()
    w1[0, 1] += 0.001
    assert math.isclose(np.linalg.det(w1), 0.998)
    assert round(math.log(0.998), 6) == -0.002002
    assert math.isclose(np.linalg.inv(w0)[0, 1], -1)  # the untransposed answer misses the check
    # non-symmetric: the transpose matters
    ns = np.array([[2.0, 3.0], [1.0, 4.0]])
    (g,) = grad_of(lambda m: torch.logdet(m), ns)
    assert np.allclose(g, np.linalg.inv(ns).T) and not np.allclose(g, np.linalg.inv(ns))


def test_q11():
    (g1,) = grad_of(lambda x: torch.linalg.vector_norm(x), np.array([3.0, 4.0]))
    (g2,) = grad_of(lambda x: (x**2).sum(), np.array([3.0, 4.0]))
    assert np.allclose(g1, [0.6, 0.8]) and np.allclose(g2, [6, 8])
    (g0,) = grad_of(lambda x: torch.linalg.vector_norm(x), np.zeros(3))
    assert np.array_equal(g0, np.zeros(3))
    (gh,) = grad_of(lambda x: torch.sqrt((x**2).sum()), np.zeros(3))
    assert np.isnan(gh).all()
    (ge,) = grad_of(lambda x: torch.sqrt((x**2).sum() + 1e-12), np.zeros(3))
    assert np.array_equal(ge, np.zeros(3))
    r = np.random.default_rng(1)
    for _ in range(5):
        (g,) = grad_of(lambda x: torch.linalg.vector_norm(x), r.standard_normal(4) * 10)
        assert math.isclose(np.linalg.norm(g), 1)


def test_q12():
    x = torch.tensor([3.0, 4.0])
    jac = torch.autograd.functional.jacobian(lambda v: v / torch.linalg.vector_norm(v), x).numpy()
    assert np.allclose(jac, [[0.128, -0.096], [-0.096, 0.072]])
    u = np.array([0.6, 0.8])
    assert np.allclose(np.eye(2) - np.outer(u, u), [[0.64, -0.48], [-0.48, 0.36]])
    assert np.allclose(np.linalg.eigvalsh(jac), [0, 0.2])
    assert np.allclose(jac @ x.numpy(), 0)
    # an orthogonal step grows the norm: |w + d|^2 = |w|^2 + |d|^2
    w, d = np.array([3.0, 4.0]), np.array([-0.4, 0.3])
    assert abs(w @ d) < 1e-15 and math.isclose(np.sum((w + d) ** 2), 25 + 0.25)


def test_q13():
    r = np.random.default_rng(2)
    xs, ys = torch.tensor(r.standard_normal((256, 5))), torch.tensor(r.standard_normal(256))
    w = torch.zeros(5, requires_grad=True)
    ((xs @ w - ys) ** 2).mean().backward()
    gmean = w.grad.clone()
    w.grad = None
    ((xs @ w - ys) ** 2).sum().backward()
    assert torch.allclose(w.grad, 256 * gmean)

    def adam_step(scale):
        p = torch.zeros(5, requires_grad=True)
        opt = torch.optim.Adam([p], lr=0.1)
        for _ in range(5):
            opt.zero_grad()
            (scale * ((xs @ p - ys) ** 2).mean()).backward()
            opt.step()
        return p.detach()

    assert torch.allclose(adam_step(1.0), adam_step(256.0), atol=1e-6)


def test_q14():
    u = np.finfo(float).eps / 2
    assert round(u / 1e-5 * 1e11, 0) == 1  # about 1e-11
    assert round(1e-10 / 6 * 1e11, 1) == 1.7  # h^2/6 with h = 1e-5: about 1.7e-11
    a1, n1, a2, n2 = 3.0e-12, 4.1e-12, 0.5000, 0.5004
    assert round(abs(a1 - n1) * 1e12, 1) == 1.1 and round(abs(a1 - n1) / n1, 2) == 0.27
    assert round(abs(a2 - n2), 4) == 4e-4 and round(abs(a2 - n2) / n2, 4) == 8e-4

    def ok(a, n, atol=1e-10, rtol=1e-6):
        return abs(a - n) <= atol + rtol * max(abs(a), abs(n))

    assert ok(a1, n1) and not ok(a2, n2)
    # the floor in practice: central difference of a smooth loss of size 1
    f = lambda x: math.cos(x) + 0.3  # noqa: E731
    num = (f(1 + 1e-5) - f(1 - 1e-5)) / 2e-5
    assert abs(num + math.sin(1)) < 1e-10


def test_q15():
    relu = lambda z: max(z, 0.0)  # noqa: E731
    h = 1e-5
    z = 1e-6
    assert math.isclose((relu(z + h) - relu(z - h)) / (2 * h), 0.55)
    assert math.isclose((z + h) / (2 * h), 0.55)
    p = 2 * h * norm.pdf(0)
    assert round(norm.pdf(0), 3) == 0.399 and round(p * 1e6) == 8
    assert math.isclose(norm.cdf(h) - norm.cdf(-h), p, rel_tol=1e-9)
    r = np.random.default_rng(3)
    zs = r.standard_normal(1_000_000)
    num = (np.maximum(zs + h, 0) - np.maximum(zs - h, 0)) / (2 * h)
    ana = (zs > 0).astype(float)
    fails = int(np.sum(np.abs(num - ana) > 1e-3))
    assert fails == int(np.sum(np.abs(zs) < h))
    assert 1 <= fails <= 20


def test_q16():
    x = 1.0
    for _ in range(10):
        x = x - 4 * x**3 / (12 * x**2)
    assert math.isclose(x, (2 / 3) ** 10) and round(x, 4) == 0.0173
    assert round(x**4 * 1e8) == 9
    y = 5.0
    y = y - 2 * y / 2  # Newton on x^2: one step
    assert y == 0
    for m in (2, 3, 4):
        assert F(2 * m - 2, 2 * m - 1) == F(1) - F(1, 2 * m - 1)
    z = 1.0
    z = z - 3 * 4 * z**3 / (12 * z**2)
    assert z == 0


def test_q17():
    hess = torch.autograd.functional.hessian(lambda v: v[0] ** 2 + 4 * v[0] * v[1] + v[1] ** 2, torch.zeros(2))
    ev, vec = np.linalg.eigh(hess.numpy())
    assert np.allclose(ev, [-2, 6])
    assert np.allclose(np.abs(vec[:, 0]), [1 / math.sqrt(2)] * 2) and vec[0, 0] * vec[1, 0] < 0
    for t in (0.1, 1.0, 3.0):
        x, y = t / math.sqrt(2), -t / math.sqrt(2)
        assert math.isclose(x**2 + 4 * x * y + y**2, -(t**2))
        x, y = t / math.sqrt(2), t / math.sqrt(2)
        assert math.isclose(x**2 + 4 * x * y + y**2, 3 * t**2)
    for f in (lambda v: v[0] ** 4 - v[1] ** 4, lambda v: v[0] ** 4 + v[1] ** 4):
        assert torch.all(torch.autograd.functional.hessian(f, torch.zeros(2)) == 0)


def test_q18():
    (g,) = grad_of(lambda x: x.max(), np.array([3.0, 7.0, 5.0]))
    assert np.array_equal(g, [0, 1, 0])
    (g,) = grad_of(lambda x: x.median(), np.array([3.0, 7.0, 5.0]))
    assert np.array_equal(g, [0, 0, 1])
    (g,) = grad_of(lambda x: x.topk(2).values.mean(), np.array([3.0, 7.0, 5.0]))
    assert np.array_equal(g, [0, 0.5, 0.5])
    (g,) = grad_of(lambda x: x.max(), np.array([7.0, 7.0, 1.0]))
    assert np.array_equal(g, [0.5, 0.5, 0])
    (g,) = grad_of(lambda x: torch.max(x, 0).values, np.array([7.0, 7.0, 1.0]))
    assert np.array_equal(g, [1, 0, 0])


def test_q19():
    g2, c = 4.0, 10.0
    change = {eta: -eta * g2 + 0.5 * eta**2 * c * g2 for eta in (0.1, 0.2, 0.25)}
    assert change[0.1] == pytest.approx(-0.2) and change[0.2] == pytest.approx(0)
    assert change[0.25] == pytest.approx(0.25)
    assert 1 / c == 0.1 and g2 / (2 * c) == 0.2
    # on an exact quadratic with this gradient and curvature
    hmat = np.diag([10.0, 1.0])
    x0 = np.array([0.2, 0.0])  # gradient (2, 0), curvature 10 along it
    loss = lambda x: 0.5 * x @ hmat @ x  # noqa: E731
    g = hmat @ x0
    assert math.isclose(np.linalg.norm(g), 2)
    for eta, want in change.items():
        assert math.isclose(loss(x0 - eta * g) - loss(x0), want, abs_tol=1e-12)


def test_q20():
    f = lambda t: brentq(lambda x: x**3 + x - t, -5, 5)  # noqa: E731
    assert math.isclose(f(2), 1)
    assert math.isclose(1 / (3 * f(2) ** 2 + 1), 0.25)
    assert round(f(2.01), 4) == 1.0025
    assert math.isclose((f(2 + 1e-6) - f(2 - 1e-6)) / 2e-6, 0.25, rel_tol=1e-6)


def test_q21():
    for w, gw, cw in ((5.0, -0.00669, 0.00665), (10.0, -4.54e-5, 4.54e-5)):
        t = torch.tensor(w, requires_grad=True)
        loss = torch.nn.functional.softplus(-t)  # log(1 + e^{-w}) with x = 1, y = 1
        (g,) = torch.autograd.grad(loss, t, create_graph=True)
        (h,) = torch.autograd.grad(g, t)
        assert g.item() == pytest.approx(gw, abs=5e-6 if w == 5 else 5e-8)
        assert h.item() == pytest.approx(cw, abs=5e-6 if w == 5 else 5e-8)
    assert round(sig(5), 5) == 0.99331
    r = np.random.default_rng(4)
    x, y, wv = r.standard_normal((50, 3)), (r.random(50) < 0.5).astype(float), r.standard_normal(3)
    lossf = lambda v: torch.nn.functional.binary_cross_entropy_with_logits(  # noqa: E731
        torch.tensor(x) @ v, torch.tensor(y), reduction="sum")
    hess = torch.autograd.functional.hessian(lossf, torch.tensor(wv)).numpy()
    p = 1 / (1 + np.exp(-x @ wv))
    assert np.allclose(hess, x.T @ np.diag(p * (1 - p)) @ x)
    assert np.linalg.eigvalsh(hess).min() > 0
    # separable data: the loss keeps falling as the weight grows
    vals = [math.log1p(math.exp(-w)) for w in (1, 5, 10, 20)]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))
    # Newton's step is 1/p: about one unit of w per iteration, never converging
    w = 1.0
    for _ in range(30):
        p = sig(w)
        step = (1 - p) / (p * (1 - p))
        assert math.isclose(step, 1 / p)
        w += step
    assert 30 < w < 32
    assert sig(40.0) == 1.0


def test_q22():
    z = torch.tensor([2.0, 1.0, 0.0])
    hess = torch.autograd.functional.hessian(
        lambda v: torch.nn.functional.cross_entropy(v[None], torch.tensor([0])), z).numpy()
    p = torch.softmax(z, 0).numpy()
    assert np.allclose(hess, np.diag(p) - np.outer(p, p))
    assert np.allclose(hess @ np.ones(3), 0)
    ev = np.linalg.eigvalsh(hess)
    assert [round(e, 3) for e in ev[::-1]] == [0.371, 0.119, 0.0]
    h2 = np.diag([0.5, 0.5]) - np.full((2, 2), 0.25)
    assert math.isclose(np.linalg.eigvalsh(h2).max(), 0.5)
    r = np.random.default_rng(5)
    for _ in range(200):
        q = r.dirichlet(np.ones(6) * 0.3)
        assert np.linalg.eigvalsh(np.diag(q) - np.outer(q, q)).max() <= 0.5 + 1e-12
    sharp = np.array([0.999, 0.0005, 0.0005])
    assert np.linalg.eigvalsh(np.diag(sharp) - np.outer(sharp, sharp)).max() < 0.002


def test_q23():
    a = np.array([[2.0, 1.0], [1.0, 1.0]])
    ainv = np.linalg.inv(a)
    assert np.allclose(ainv, [[1, -1], [-1, 2]])
    da = np.zeros((2, 2))
    da[0, 0] = 0.01
    pred = ainv - ainv @ da @ ainv
    assert np.allclose(pred, [[0.99, -0.99], [-0.99, 1.99]])
    exact = np.linalg.inv(a + da)
    assert np.allclose(exact, np.array([[1, -1], [-1, 2.01]]) / 1.01)
    assert [round(v, 6) for v in (exact[0, 0], exact[1, 1])] == [0.990099, 1.990099]
    assert round(np.abs(exact - pred).max() * 1e5, 1) == 9.9
    # the gradient of c' A^-1 b
    r = np.random.default_rng(6)
    m, c, b = r.standard_normal((3, 3)) + 3 * np.eye(3), r.standard_normal(3), r.standard_normal(3)
    (g,) = grad_of(lambda mm: torch.tensor(c) @ torch.linalg.solve(mm, torch.tensor(b)), m)
    mi = np.linalg.inv(m)
    assert np.allclose(g, -mi.T @ np.outer(c, b) @ mi.T)


def test_q24():
    b = np.array([[0.0, 1.0], [1.0, 0.0]])
    u = np.array([1.0, 0.0])
    assert u @ b @ u == 0
    for eps in (1e-2, 1e-3):
        ev = np.linalg.eigvalsh(np.diag([3.0, 1.0]) + eps * b)
        assert np.allclose(ev, [2 - math.sqrt(1 + eps**2), 2 + math.sqrt(1 + eps**2)])
        assert math.isclose(ev[1], 3 + eps**2 / 2, rel_tol=1e-9)
        ev = np.linalg.eigvalsh(np.eye(2) + eps * b)
        assert np.allclose(ev, [1 - eps, 1 + eps])
    top = lambda e: np.linalg.eigvalsh(np.eye(2) + e * b).max()  # noqa: E731
    assert math.isclose(top(1e-4), top(-1e-4))  # 1 + |eps|: a kink at 0
    r = np.random.default_rng(7)
    s = r.standard_normal((4, 4))
    s = s + s.T
    ds = r.standard_normal((4, 4))
    ds = (ds + ds.T) * 1e-6
    lam, vec = np.linalg.eigh(s)
    lam2 = np.linalg.eigvalsh(s + ds)
    assert np.allclose(lam2 - lam, [vec[:, i] @ ds @ vec[:, i] for i in range(4)], atol=1e-10)


def test_q25():
    def run(theta, steps=3, lr=0.5):
        w = 0 * theta
        for _ in range(steps):
            w = w - lr * (w - theta)
        return w

    th = torch.tensor(2.0, requires_grad=True)
    w3 = run(th)
    loss = 0.5 * (w3 - 1) ** 2
    loss.backward()
    assert math.isclose(w3.item(), 1.75)
    assert math.isclose(th.grad.item(), 0.65625) and round(th.grad.item(), 3) == 0.656
    assert F(1) - F(1, 2) ** 3 == F(7, 8)
    ws = [run(2.0, k) for k in (1, 2, 3)]
    assert ws == [1, 1.5, 1.75]
    implicit = (2 - 1) * 1.0
    assert implicit == 1
    th = torch.tensor(2.0, requires_grad=True)
    (0.5 * (run(th, 60) - 1) ** 2).backward()
    assert math.isclose(th.grad.item(), implicit, rel_tol=1e-12)
    th = torch.tensor(2.0, requires_grad=True)
    run(th, 20, lr=2.5).backward()
    assert abs(th.grad.item()) > 1e3  # unstable inner learning rate: 1 - 1.5**20
