"""Every number and error message printed in the answers to Book 20, chapter 13 (Backpropagation and Autodiff), on torch CPU."""

import math
import warnings

import numpy as np
import pytest
import torch
from torch.func import jvp, vjp

NONNUMERIC = {}
D = torch.float64


def leaf(v):
    return torch.tensor(v, dtype=D, requires_grad=True)


def test_q1():
    w, b, x = leaf(0.5), leaf(-1.0), leaf(2.0)
    loss = -torch.nn.functional.logsigmoid(w * x + b)
    loss.backward()
    assert math.isclose(loss.item(), math.log(2)) and round(loss.item(), 3) == 0.693
    assert (w.grad.item(), b.grad.item(), x.grad.item()) == (-1.0, -0.5, -0.25)
    w2, b2 = 0.5 + 0.1, -1 + 0.05
    assert math.isclose(w2 * 2 + b2, 0.25) and round(1 / (1 + math.exp(-0.25)), 2) == 0.56
    z = leaf(0.0)
    (-torch.log1p(-torch.sigmoid(z))).backward()
    assert z.grad.item() == 0.5


def test_q2():
    z = leaf([0.0, 0, 0, 0])
    loss = torch.nn.functional.cross_entropy(z[None], torch.tensor([0]), label_smoothing=0.1)
    loss.backward()
    assert torch.allclose(z.grad, torch.tensor([-0.675, 0.225, 0.225, 0.225], dtype=D))
    assert math.isclose(loss.item(), math.log(4)) and round(math.log(37), 2) == 3.61
    gap = leaf([math.log(37), 0, 0, 0])
    torch.nn.functional.cross_entropy(gap[None], torch.tensor([0]), label_smoothing=0.1).backward()
    assert gap.grad.abs().max().item() < 1e-12
    assert round(math.log(0.9925 / 0.0025), 2) == 5.98


def test_q3():
    for op, want in [(lambda x, y: x + y, (4, 4)), (lambda x, y: x * y, (-8, 12)), (lambda x, y: x / y, (-2, -3))]:
        x, y = leaf(3.0), leaf(-2.0)
        op(x, y).backward(torch.tensor(4.0, dtype=D))
        assert (x.grad.item(), y.grad.item()) == want
    x, y = leaf(3.0), leaf(-0.01)
    (x / y).backward(torch.tensor(4.0, dtype=D))
    assert round(y.grad.item()) == -120_000


def test_q4():
    passes = 2 * 10**6
    assert passes * 0.010 == 2e4 and round(passes * 0.010 / 3600, 1) == 5.6 and round((10**6 + 1) * 0.010 / 3600, 1) == 2.8
    torch.manual_seed(0)
    w = torch.randn(50, dtype=D, requires_grad=True)
    loss = lambda v: (torch.sin(v) ** 2).sum()  # noqa: E731
    loss(w).backward()
    h = 1e-5
    fd = torch.stack([(loss(w.detach() + h * e) - loss(w.detach() - h * e)) / (2 * h) for e in torch.eye(50, dtype=D)])
    assert torch.allclose(fd, w.grad, atol=1e-8)


def test_q5():
    w = leaf(3.0)
    loss = w**2
    seen = []
    for _ in range(3):
        loss.backward(retain_graph=True)
        seen.append(w.grad.item())
    assert seen == [6.0, 12.0, 18.0]
    w.grad = None
    loss.backward()
    assert w.grad.item() == 6.0


def test_q6():
    from scipy import stats

    assert round(stats.norm.sf(1), 3) == 0.159 and round(stats.norm.sf(3), 4) == 0.0013 and round(1 / stats.norm.sf(3), -1) == 740
    assert round(stats.norm.sf(2.05), 3) == 0.020 and 256 * stats.norm.sf(3) < 1
    torch.manual_seed(0)
    z = (torch.randn(400_000, dtype=D) - 1).requires_grad_()
    torch.relu(z).sum().backward()
    assert abs(z.grad.mean().item() - stats.norm.sf(1)) < 0.002
    z.grad = None
    torch.nn.functional.leaky_relu(z, 0.01).sum().backward()
    assert set(z.grad.unique().tolist()) == {0.01, 1.0}


def test_q7():
    x = leaf(0.5)
    y = torch.tanh(x)
    y.backward()
    assert round(y.item(), 3) == 0.462 and round(x.grad.item(), 3) == 0.786
    assert math.isclose(x.grad.item(), 1 - y.item() ** 2) and round(1 - math.tanh(3) ** 2, 4) == 0.0099
    assert y.grad_fn.name() == "TanhBackward0"


def test_q8():
    x = leaf([1.0, 2])
    w1, w2 = leaf([[1.0, -1], [0, 1]]), leaf([1.0, 2])
    a = w1 @ x
    h = torch.relu(a)
    yh = w2 @ h
    loss = 0.5 * (yh - 1) ** 2
    loss.backward()
    assert a.tolist() == [-1, 2] and h.tolist() == [0, 2] and yh.item() == 4 and loss.item() == 4.5
    assert w2.grad.tolist() == [0, 6] and w1.grad.tolist() == [[0, 0], [6, 12]] and x.grad.tolist() == [0, 6]
    w1n, w2n = w1.detach() - 0.1 * w1.grad, w2.detach() - 0.1 * w2.grad
    assert torch.allclose(w1n[1], torch.tensor([-0.6, -0.2], dtype=D)) and (torch.relu(w1n @ x.detach()) == 0).all()
    assert (w2n @ torch.relu(w1n @ x.detach())).item() == 0


def test_q9():
    ell = leaf([1.0] * 10)
    a, b = ell[:2], ell[2:]
    (0.5 * (a.mean() + b.mean())).backward()
    assert torch.allclose(ell.grad, torch.tensor([0.25] * 2 + [1 / 16] * 8, dtype=D))
    ell.grad = None
    ell.mean().backward()
    assert torch.allclose(ell.grad, torch.full((10,), 0.1, dtype=D))


def test_q10():
    n = [100, 300, 200, 400]
    tok = leaf([1.0] * 1000)
    parts = torch.split(tok, n)
    for p in parts:
        (p.mean() / 4).backward(retain_graph=True)
    got = [tok.grad[sum(n[:k])].item() for k in range(4)]
    assert np.allclose(got, [1 / 400, 1 / 1200, 1 / 800, 1 / 1600]) and math.isclose(got[0] / got[3], 4)
    tok.grad = None
    for p in parts:
        (p.sum() / 1000).backward(retain_graph=True)
    assert torch.allclose(tok.grad, torch.full((1000,), 1e-3, dtype=D))


def test_q11():
    def f(v):
        return torch.stack([v[0] * v[1], torch.sin(v[0])])

    p = torch.tensor([1.0, 2], dtype=D)
    jv = jvp(f, (p,), (torch.tensor([1.0, 0], dtype=D),))[1]
    (uj,) = vjp(f, p)[1](torch.tensor([1.0, 1], dtype=D))
    assert torch.allclose(jv, torch.tensor([2, math.cos(1)], dtype=D)) and round(math.cos(1), 3) == 0.540
    assert torch.allclose(uj, torch.tensor([2 + math.cos(1), 1], dtype=D)) and round(2 + math.cos(1), 3) == 2.540
    jac = torch.autograd.functional.jacobian(f, p)
    assert torch.allclose(jac @ torch.tensor([1.0, 1], dtype=D), torch.tensor([3, math.cos(1)], dtype=D))
    (u2,) = vjp(f, p)[1](torch.tensor([0.0, 1], dtype=D))
    assert torch.allclose(u2, torch.tensor([math.cos(1), 0], dtype=D))


def saved_bytes(fn, *args):
    out = []

    def pack(t):
        out.append(t.numel() * t.element_size())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn(*args)
    return out


def test_q12():
    x, w = torch.randn(64, 4096, requires_grad=True), torch.randn(4096, 4096, requires_grad=True)
    assert saved_bytes(lambda a, b: a + b, x, x) == []
    assert len(saved_bytes(lambda a: a * x, x)) == 2
    assert len(saved_bytes(torch.exp, x)) == 1 and len(saved_bytes(torch.sum, x)) == 0
    mm = saved_bytes(torch.matmul, x, w)
    assert 64 * 4096 * 4 in mm and 64 * 4096 * 4 == 2**20


def test_q13():
    x = leaf(3.0)
    (x.detach() ** 2 * x).backward()
    assert x.grad.item() == 9.0 and 3 * 3.0**2 == 27
    x.grad = None
    (x.detach() * x**2).backward()
    assert x.grad.item() == 18.0


def test_q14():
    w = leaf(2.0)
    h = w * 3
    (h**2).backward()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        assert h.grad is None
    assert w.grad.item() == 36.0 and any("not a leaf" in str(m.message) for m in ws)
    w = leaf(2.0)
    h = w * 3
    h.retain_grad()
    (h**2).backward()
    assert h.grad.item() == 12.0
    w = leaf(2.0)
    with torch.no_grad():
        h = w * 3
    with pytest.raises(RuntimeError):
        (h**2).backward()
    assert not torch.randn(3, requires_grad=True).to(D).is_leaf


def test_q15():
    w = leaf(2.0)
    t = torch.exp(w)
    t.backward()
    with pytest.raises(RuntimeError, match="Trying to backward through the graph a second time"):
        (2 * t).backward()
    w = leaf(2.0)
    t = torch.exp(w)
    (t + 2 * t).backward()
    assert math.isclose(w.grad.item(), 3 * math.e**2) and round(w.grad.item(), 2) == 22.17
    w = leaf(2.0)
    t = torch.exp(w)
    t.backward(retain_graph=True)
    (2 * t).backward()
    assert math.isclose(w.grad.item(), 3 * math.e**2)


def test_q16():
    def a(x):
        y = x.exp()
        y.add_(1)
        y.sum().backward()

    def b(x):
        y = x * 2
        y.add_(1)
        y.sum().backward()

    def c(x):
        y = x**2
        y.add_(1)
        y.sum().backward()

    def d(x):
        y = x * 2
        z = y**2
        y.add_(1)
        z.sum().backward()

    for fn, tag in [(a, "output 0 of Exp"), (d, "output 0 of Add")]:
        with pytest.raises(RuntimeError, match="is at version 1; expected version 0 instead") as e:
            fn(leaf([0.5, 1.0]))
        assert tag in str(e.value) and "needed for gradient computation" in str(e.value)
    x = leaf([0.5, 1.0])
    b(x)
    assert x.grad.tolist() == [2, 2]
    x = leaf([0.5, 1.0])
    c(x)
    assert x.grad.tolist() == [1, 2]
    x = leaf([0.5, 1.0])
    y = x.exp()
    y = y + 1
    y.sum().backward()
    assert torch.allclose(x.grad, x.detach().exp())


def test_q17():
    w = torch.ones(3, requires_grad=True)
    w.grad = torch.ones(3)
    with pytest.raises(RuntimeError, match="a leaf Variable that requires grad is being used in an in-place operation"):
        w -= 0.1 * w.grad
    with torch.no_grad():
        w -= 0.1 * w.grad
    assert w.is_leaf and torch.allclose(w, torch.full((3,), 0.9))
    v = w - 0.1 * w.grad
    assert not v.is_leaf
    # the rebinding loop does not stop silently: the second step fails, since a non-leaf's grad is None
    u = torch.tensor(1.0, requires_grad=True)
    ((3 * u) ** 2).backward()
    u = u - 0.1 * u.grad
    ((3 * u) ** 2).backward()
    with pytest.warns(UserWarning), pytest.raises(TypeError):
        u = u - 0.1 * u.grad


def test_q18():
    z = leaf([0.3, -0.2, 0.7])
    p = torch.softmax(z, 0)
    jac = torch.diag(p) - torch.outer(p, p)
    assert torch.allclose(torch.autograd.functional.jacobian(lambda v: torch.softmax(v, 0), z.detach()), jac.detach())
    p = torch.tensor([0.5, 0.3, 0.2], dtype=D)
    u = torch.tensor([1.0, 0, 0], dtype=D)
    assert torch.allclose(p * (u - p @ u), torch.tensor([0.25, -0.15, -0.10], dtype=D))
    assert torch.allclose(p * (torch.ones(3, dtype=D) - p.sum()), torch.zeros(3, dtype=D))
    assert 100_000**2 == 10**10


def test_q19():
    g = torch.tensor([1.0, 0, 0, 0], dtype=D)
    x = leaf([1.0, 2, 3, 4])
    (x - x.mean()).backward(g)
    assert x.grad.tolist() == [0.75, -0.25, -0.25, -0.25]
    x = leaf([1.0, 2, 3, 4])
    s = x.std(unbiased=False)
    yh = (x - x.mean()) / s
    yh.backward(g)
    assert math.isclose(s.item(), math.sqrt(1.25)) and round(s.item(), 3) == 1.118
    assert torch.allclose(x.grad, torch.tensor([0.268, -0.358, -0.089, 0.179], dtype=D), atol=5e-4)
    yd = yh.detach()
    formula = (g - g.mean() - yd * (g * yd).mean()) / s.detach()
    assert torch.allclose(formula, x.grad) and round((g * yd).mean().item(), 3) == -0.335
    assert abs(x.grad.sum().item()) < 1e-12 and abs(x.grad @ (x.detach() - 2.5)).item() < 1e-12
    assert round(yd[0].item() * (g * yd).mean().item(), 2) == 0.45


def test_q20():
    table = torch.zeros(10, 1, dtype=D, requires_grad=True)
    idx = torch.tensor([3, 7, 3, 3])
    out = table[idx]
    out.backward(torch.tensor([[1.0], [2], [3], [4]], dtype=D))
    want = np.zeros(10)
    want[3], want[7] = 8, 2
    assert np.allclose(table.grad.numpy().ravel(), want) and (table.grad != 0).sum().item() == 2
    g = np.array([1.0, 2, 3, 4])
    wrong = np.zeros(10)
    wrong[idx.numpy()] = g
    assert wrong[3] in (1, 3, 4) and wrong[3] != 8
    right = np.zeros(10)
    np.add.at(right, idx.numpy(), g)
    assert np.allclose(right, want)
    emb = torch.nn.Embedding(10, 1)
    opt = torch.optim.SGD(emb.parameters(), lr=0.1, momentum=0.9)
    emb(torch.tensor([3])).sum().backward()
    opt.step()
    opt.zero_grad()
    before = emb.weight.detach().clone()
    emb(torch.tensor([5])).sum().backward()
    opt.step()
    assert emb.weight[3].item() != before[3].item()


def test_q21():
    w, x = leaf(1.5), leaf(2.0)
    (gx,) = torch.autograd.grad(w * x**2, x, create_graph=True)
    pen = gx**2
    pen.backward()
    assert gx.item() == 6 and pen.item() == 36 and w.grad.item() == 48
    w, x = leaf(1.5), leaf(2.0)
    (gx,) = torch.autograd.grad(w * x**2, x)
    with pytest.raises(RuntimeError, match="element 0 of tensors does not require grad and does not have a grad_fn"):
        (gx**2).backward()


def test_q22():
    h = 1e-4
    one = (math.exp(h) - 1) / h - 1
    cen = (math.exp(h) - math.exp(-h)) / (2 * h) - 1
    assert math.isclose(one, h / 2, rel_tol=1e-3) and math.isclose(cen, h * h / 6, rel_tol=1e-3)
    e32, e64 = np.finfo(np.float32).eps, np.finfo(np.float64).eps
    assert round(float(e32), 8) == 1.2e-7 and round(float(e32) ** 0.5, 4) == 3e-4 and round(e64**0.5, 9) == 1.5e-8
    assert round(float(e32) ** (1 / 3), 3) == 5e-3 and round(e64 ** (1 / 3), 6) == 6e-6
    assert round(float(e32) ** (2 / 3) * 1e5, 1) == 2.4 and round(e64 ** (2 / 3) * 1e11) == 4
    hs = 10.0 ** -np.arange(1, 7)
    x = np.float32(0.3)
    err = [abs((np.exp(x + np.float32(k)) - np.exp(x - np.float32(k))) / np.float32(2 * k) - np.exp(x)) for k in hs]
    assert int(np.argmin(err)) in (1, 2)
    assert np.float32(1) + np.float32(1e-10) - np.float32(1) == 0
    h32, one32 = np.float32(1e-4), np.float32(1)
    e1 = abs((np.exp(h32) - one32) / h32 - one32)
    e2 = abs((np.exp(h32) - np.exp(-h32)) / (2 * h32) - one32)
    assert round(float(e1) * 1e4, 1) == 1.7 and round(float(e2) * 1e4, 1) == 1.7


def test_q23():
    def cost(shapes):
        total, cur = 0, shapes[0]
        for nxt in shapes[1:]:
            total += cur[0] * cur[1] * nxt[1]
            cur = (cur[0], nxt[1])
        return total

    inp = cost([(1000, 1000), (1000, 1000)]) + 1 * 1000 * 1000
    out = cost([(1, 1000), (1000, 1000), (1000, 1000)])
    assert inp == 10**9 + 10**6 and out == 2 * 10**6 and round(inp / out) == 500


def test_q24():
    for fn in (torch.sqrt, torch.log):
        x = leaf([-1.0, 0.0, 4.0])
        y = torch.where(x > 0, fn(x), torch.zeros_like(x))
        assert torch.isfinite(y).all()
        y.sum().backward()
        if fn is torch.sqrt:
            assert torch.isnan(x.grad[:2]).all() and x.grad[2].item() == 0.25
        else:
            assert x.grad[0].item() == 0 and math.copysign(1, x.grad[0].item()) == -1
            assert torch.isnan(x.grad[1]) and x.grad[2].item() == 0.25
        x = leaf([-1.0, 0.0, 4.0])
        safe = fn(torch.where(x > 0, x, torch.ones_like(x)))
        torch.where(x > 0, safe, torch.zeros_like(x)).sum().backward()
        assert x.grad.tolist() == [0.0, 0.0, 0.25]


def test_q25():
    def run(cut):
        a = leaf(0.9)
        h = torch.tensor(0.0, dtype=D)
        for k in range(50):
            if k == cut:
                h = h.detach()
            h = a * h + 1
        h.backward()
        return h.item(), a.grad.item()

    h50, full = run(None)
    _, trunc = run(40)
    a = 0.9
    closed = (-(50) * a**49 * (1 - a) + (1 - a**50)) / (1 - a) ** 2
    assert math.isclose(full, closed) and round(h50, 2) == 9.95 and round(full, 1) == 96.6
    assert round(trunc, 1) == 64.6 and round(trunc / full, 3) == 0.668
    assert math.isclose(trunc, sum(a ** (j - 1) * (1 - a ** (50 - j)) / (1 - a) for j in range(1, 11)))
    assert round(10 * a**10 / (1 - a), 1) == 34.9 and round(full - trunc, 1) == 32.1 and round(1 / (1 - a) ** 2) == 100
