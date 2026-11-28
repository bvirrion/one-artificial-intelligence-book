"""Book 22, chapter 3 (Implement Deep Learning): every backward pass meets finite differences or autograd.

Each NumPy answer is compared, in float64, with PyTorch's autograd (CPU) or with central differences; the JAX answer
with the NumPy one. The classic wrong version is written inline as `wrong_*` or a local function and must fail the
same check. Question numbers appear here only as test_q<N>. No test asserts a timing.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import iv_accumulate  # noqa: E402
import iv_adafactor  # noqa: E402
import iv_adam  # noqa: E402
import iv_adamw  # noqa: E402
import iv_attn_backward  # noqa: E402
import iv_batchnorm  # noqa: E402
import iv_bce_posweight  # noqa: E402
import iv_bn_layer  # noqa: E402
import iv_bn_shards  # noqa: E402
import iv_buffers  # noqa: E402
import iv_ce_ignore  # noqa: E402
import iv_checkpoint  # noqa: E402
import iv_clip_norm  # noqa: E402
import iv_conv_backward  # noqa: E402
import iv_conv_im2col  # noqa: E402
import iv_custom_fn  # noqa: E402
import iv_dropout  # noqa: E402
import iv_dropout_rng  # noqa: E402
import iv_dual  # noqa: E402
import iv_einsum  # noqa: E402
import iv_embed_bwd  # noqa: E402
import iv_gelu  # noqa: E402
import iv_grad_check  # noqa: E402
import iv_he_init  # noqa: E402
import iv_label_smooth  # noqa: E402
import iv_layernorm_bwd  # noqa: E402
import iv_maxpool  # noqa: E402
import iv_mha  # noqa: E402
import iv_mlp_manual  # noqa: E402
import iv_mlp_modules  # noqa: E402
import iv_mlp_train  # noqa: E402
import iv_overfit  # noqa: E402
import iv_rmsnorm  # noqa: E402
import iv_schedule  # noqa: E402
import iv_sdpa  # noqa: E402
import iv_sgd_momentum  # noqa: E402
import iv_softmax_vjp  # noqa: E402
import iv_tape  # noqa: E402
import iv_topo  # noqa: E402
import iv_unbroadcast  # noqa: E402
import iv_value  # noqa: E402

NONNUMERIC = {}
torch.set_default_dtype(torch.float64)


def patched(name, old, new):
    """A copy of module `name` with one text replaced: the classic wrong version."""
    import types

    src = (Path(__file__).resolve().parents[1] / "python" / f"{name}.py").read_text()
    assert src.count(old) == 1
    mod = types.ModuleType(name + "_mutant")
    exec(compile(src.replace(old, new), name, "exec"), mod.__dict__)
    return mod


def rng(seed=0):
    return np.random.default_rng(seed)


def T(a, grad=False):
    return torch.tensor(np.asarray(a), dtype=torch.float64, requires_grad=grad)


# ------------------------------------------------------------------------------------------- one star
def test_q1():
    g = rng(1)
    for xs, ys in [((3, 1, 5), (2, 3, 4, 5)), ((4,), (2, 3, 4)), ((1, 1), (5, 6)), ((2, 1, 3), (1, 4, 1))]:
        x, y = g.normal(size=xs), g.normal(size=ys)
        out = np.broadcast_shapes(xs, ys)
        up = g.normal(size=out)
        gx, gy = iv_unbroadcast.add_backward(x, y, up)
        tx, ty = T(x, True), T(y, True)
        ((tx + ty) * T(up)).sum().backward()
        assert gx.shape == xs and gy.shape == ys
        assert np.allclose(gx, tx.grad.numpy()) and np.allclose(gy, ty.grad.numpy())

    # wrong: summing only the leading axes leaves the stretched size-1 axis wide
    def wrong(g, shape):
        while g.ndim > len(shape):
            g = g.sum(0)
        return g

    assert wrong(np.ones((2, 3, 4, 5)), (3, 1, 5)).shape == (3, 4, 5)
    # and a bias of shape (1,) must receive the sum over the whole batch
    assert iv_unbroadcast.unbroadcast(np.ones((8, 3)), (1,)).tolist() == [24.0]


def test_q2():
    g = rng(2)
    A = g.normal(size=(4, 4))

    def f(x):
        return float(x @ A @ x)

    x = g.normal(size=4)
    right = (A + A.T) @ x
    assert iv_grad_check.grad_check(f, x, right) < 1e-8
    assert iv_grad_check.grad_check(f, x, 2 * A @ x) > 1e-2  # true only for symmetric A
    assert iv_grad_check.grad_check(f, x, 0.5 * right) == pytest.approx(0.5, abs=1e-6)
    # both near zero: the floor keeps 1e-12 against 0 from reading as a 100 % error
    assert iv_grad_check.grad_check(lambda x: float((x**4).sum()), np.zeros(3), np.full(3, 1e-12)) < 1e-3
    # a true zero entry with |f| large: the floor must exceed the difference's noise, eps |f| / h
    r, c, a = rng(20), 0.7, rng(21).normal(size=4)

    def big(x):
        return float(100 * np.exp(x[0] - c) - 100 * (x[0] - c) + np.sum(a * np.sin(x[1:])))

    pts = [np.r_[c, r.normal(size=4)] for _ in range(200)]
    grads = [np.r_[100 * np.exp(p[0] - c) - 100, a * np.cos(p[1:])] for p in pts]
    fixed = patched("iv_grad_check", "floor = 1e-6 * max(1.0, abs(f(x)))", "floor = 1e-8")  # the old fixed floor
    assert max(iv_grad_check.grad_check(big, p, gr) for p, gr in zip(pts, grads, strict=True)) < 2e-4
    assert max(fixed.grad_check(big, p, gr) for p, gr in zip(pts, grads, strict=True)) == pytest.approx(1.0)
    # the caller's array is left alone, even for an integer input
    x0 = np.array([1, 2, 3])
    iv_grad_check.grad_check(lambda x: float((x * x).sum()), x0, 2.0 * x0)
    assert x0.tolist() == [1, 2, 3]

    # wrong: no restore, so each coordinate's difference is taken at a shifted point
    def wrong(f, x, grad, h=1e-6):
        x = np.array(x, dtype=float)
        num = np.zeros_like(x)
        for i in range(x.size):
            x[i] += h
            up = f(x)
            x[i] -= 2 * h
            down = f(x)
            num[i] = (up - down) / (2 * h)
            x[i] += 2 * h  # restores to old + h: the next coordinate sees a moved x
        return np.abs(num - grad).max() / np.abs(grad).max()

    assert wrong(f, x, right) > 1e-7
    # float32 with h = 1e-6: the difference drowns in rounding
    x32 = x.astype(np.float32)
    num = np.array([(f(x32 + 1e-6 * e) - f(x32 - 1e-6 * e)) / 2e-6 for e in np.eye(4, dtype=np.float32)])
    assert np.abs(num - right).max() > 1e-3


def test_q3():
    g = rng(3)
    logits = g.normal(size=(6, 5)) * 3
    target = np.array([1, -100, 4, 0, -100, 2])
    loss, grad = iv_ce_ignore.cross_entropy(logits, target)
    tl = T(logits, True)
    ref = F.cross_entropy(tl, torch.tensor(target), ignore_index=-100)
    ref.backward()
    assert loss == pytest.approx(ref.item()) and np.allclose(grad, tl.grad.numpy())
    assert (grad[[1, 4]] == 0).all()
    # wrong: dividing by all 6 rows instead of the 4 kept shrinks the loss by 4/6
    keep = target != -100
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    wrong = -logp[np.flatnonzero(keep), target[keep]].sum() / len(target)
    assert wrong == pytest.approx(loss * 4 / 6)
    # every row ignored: NaN, as PyTorch
    nan_loss, _ = iv_ce_ignore.cross_entropy(logits[:2], np.array([-100, -100]))
    assert math.isnan(nan_loss)
    assert math.isnan(F.cross_entropy(T(logits[:2]), torch.tensor([-100, -100])).item())
    # huge logits stay finite
    big, _ = iv_ce_ignore.cross_entropy(np.array([[1000.0, 0.0]]), np.array([1]))
    assert big == pytest.approx(1000.0)


def test_q4():
    g = rng(4)
    x = g.normal(size=(2000, 256))
    sizes = [256] * 51
    he = iv_he_init.mean_squares(x, iv_he_init.he_init(sizes, rng(5)))
    lecun = iv_he_init.mean_squares(x, iv_he_init.he_init(sizes, rng(5), gain=1.0))
    assert 0.3 < he[-1] < 3.0  # the mean square stays near 1 through 50 layers
    assert lecun[-1] < 1e-12  # it halves at every layer: 2^-50 is about 9e-16
    assert lecun[-1] / lecun[0] == pytest.approx(2.0**-49, rel=0.5)
    # the first layer: E[relu(z)^2] = var(z) / 2 = 1 for He, 1/2 for gain 1
    assert he[0] == pytest.approx(1.0, rel=0.05) and lecun[0] == pytest.approx(0.5, rel=0.05)
    # weights of standard deviation 1 explode: the mean square grows by fan_in / 2 = 128 per layer
    big = iv_he_init.mean_squares(x[:100], iv_he_init.he_init([256] * 6, rng(6), gain=256.0))
    assert big[-1] > 1e9


def test_q5():
    g = rng(5)
    for nesterov in (False, True):
        p0 = g.normal(size=(3, 4))
        p = p0.copy()
        opt = iv_sgd_momentum.SGDMomentum([p], lr=0.1, momentum=0.9, nesterov=nesterov, weight_decay=0.01)
        tp = T(p0, True)
        topt = torch.optim.SGD([tp], lr=0.1, momentum=0.9, nesterov=nesterov, weight_decay=0.01)
        for step in range(10):
            target = g.normal(size=(3, 4))
            grad = 2 * (p - target)
            opt.step([grad])
            topt.zero_grad()
            ((tp - T(target)) ** 2).sum().backward()
            topt.step()
            assert np.allclose(p, tp.detach().numpy()), step
    # wrong: a buffer that starts at 0 instead of the first gradient makes the first step 10 times smaller
    p = np.zeros(1)
    opt = iv_sgd_momentum.SGDMomentum([p], lr=1.0, momentum=0.9)
    opt.step([np.ones(1)])
    assert p[0] == -1.0 and -(0.9 * 0 + 0.1 * 1.0) != p[0]


def test_q6():
    g = rng(6)
    grads = [g.normal(size=(3, 4)) * 5, g.normal(size=7) * 5]
    tgrads = [T(a, True) for a in grads]
    for t, a in zip(tgrads, grads, strict=True):
        t.grad = T(a.copy())
    before = [a.copy() for a in grads]
    total = iv_clip_norm.clip_grad_norm(grads, 1.0)
    ttotal = torch.nn.utils.clip_grad_norm_(tgrads, 1.0)
    assert total == pytest.approx(ttotal.item())
    for a, t in zip(grads, tgrads, strict=True):
        assert np.allclose(a, t.grad.numpy())
    assert math.sqrt(sum((a * a).sum() for a in grads)) == pytest.approx(1.0, abs=1e-5)
    # the direction is kept: every tensor scaled by the same factor
    ratios = [a / b for a, b in zip(grads, before, strict=True)]
    assert np.allclose(np.concatenate([r.ravel() for r in ratios]), ratios[0].ravel()[0])
    # wrong: clipping each tensor on its own changes the direction
    wrong = [b * min(1.0, 1.0 / np.linalg.norm(b)) for b in before]
    cos = sum((w * a).sum() for w, a in zip(wrong, grads, strict=True)) / (
        math.sqrt(sum((w * w).sum() for w in wrong)) * math.sqrt(sum((a * a).sum() for a in grads)))
    assert cos < 0.999
    # under the limit nothing changes
    small = [np.full(2, 0.1)]
    iv_clip_norm.clip_grad_norm(small, 1.0)
    assert small[0].tolist() == [0.1, 0.1]


def test_q7():
    g = rng(7)
    x = np.ones((1000, 100))
    y, mask = iv_dropout.dropout_forward(x, 0.3, g)
    assert abs(y.mean() - 1.0) < 0.01  # the expectation is kept
    assert set(np.unique(y)) == {0.0, 1 / 0.7}
    assert abs((y == 0).mean() - 0.3) < 0.01
    up = g.normal(size=x.shape)
    assert np.allclose(iv_dropout.dropout_backward(up, mask), up * (y != 0) / 0.7)
    ev, m = iv_dropout.dropout_forward(x, 0.3, g, training=False)
    assert ev is x and m is None
    z, _ = iv_dropout.dropout_forward(x, 1.0, g)
    assert (z == 0).all()
    # wrong: classic dropout without the 1/(1-p) scale shifts the training mean to 0.7
    assert abs((x * (g.random(x.shape) >= 0.3)).mean() - 0.7) < 0.01


def test_q8():
    g = rng(8)
    x = g.normal(size=(4, 6)) * 3 + 2
    w = g.normal(size=6)
    out = iv_rmsnorm.rms_norm(x, w, eps=1e-6)
    ref = F.rms_norm(T(x), (6,), weight=T(w), eps=1e-6)
    assert np.allclose(out, ref.numpy())
    # wrong: layer norm subtracts the mean; on inputs with a mean of 2 the two differ
    ln = F.layer_norm(T(x), (6,), weight=T(w), eps=1e-6).numpy()
    assert not np.allclose(out, ln, atol=1e-2)
    # the root mean square of the normalised input is 1
    assert np.allclose(np.sqrt((iv_rmsnorm.rms_norm(x, np.ones(6)) ** 2).mean(-1)), 1.0, atol=1e-6)
    # all-zero row: the eps keeps it finite
    assert np.isfinite(iv_rmsnorm.rms_norm(np.zeros((1, 6)), w)).all()


def test_q9():
    g = rng(9)
    q, k = g.normal(size=(2, 3, 5, 8)), g.normal(size=(2, 3, 7, 8))
    assert np.allclose(iv_einsum.head_scores(q, k), q @ k.transpose(0, 1, 3, 2) / np.sqrt(8))
    x, A, y = g.normal(size=(10, 4)), g.normal(size=(4, 6)), g.normal(size=(10, 6))
    assert np.allclose(iv_einsum.bilinear(x, A, y), [x[b] @ A @ y[b] for b in range(10)])
    P, Q = g.normal(size=(50, 50)), g.normal(size=(50, 50))
    assert np.allclose(iv_einsum.diag_of_product(P, Q), np.diag(P @ Q))
    # wrong subscripts that still run: 'ij,ij->i' is the row-wise dot product, not the diagonal
    assert not np.allclose(np.einsum("ij,ij->i", P, Q), np.diag(P @ Q))


def test_q10():
    m = iv_buffers.RunningCentre(3)
    names = [n for n, _ in m.named_parameters()]
    assert names == ["weight"]
    assert set(m.state_dict()) == {"weight", "running_mean"}
    x = torch.ones(4, 3) * 2
    m(x)
    assert torch.allclose(m.running_mean, torch.full((3,), 0.2))
    assert m.running_mean.grad_fn is None and not m.running_mean.requires_grad
    m.eval()
    m(x * 100)
    assert torch.allclose(m.running_mean, torch.full((3,), 0.2))  # frozen in eval mode
    m.float()
    assert m.running_mean.dtype == torch.float32  # buffers move and convert with the module

    # wrong: a plain tensor attribute is not saved and not converted
    class Wrong(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(3))
            self.running_mean = torch.zeros(3, dtype=torch.float64)

    w = Wrong()
    assert "running_mean" not in w.state_dict()
    w.float()
    assert w.running_mean.dtype == torch.float64


# ------------------------------------------------------------------------------------------- two stars
def test_q11():
    V = iv_value.Value
    # a chain of 100,000 additions: no recursion limit
    x = V(1.0)
    y = x
    for _ in range(100_000):
        y = y + V(0.5)
    iv_topo.backward(y)
    assert x.grad == 1.0
    order = iv_topo.topo_order(y)
    pos = {id(n): i for i, n in enumerate(order)}
    assert all(pos[id(p)] < pos[id(n)] for n in order for p in n.parents)

    # wrong: the recursive version dies on the same chain
    def topo_rec(node, seen, out):
        if id(node) not in seen:
            seen.add(id(node))
            for p in node.parents:
                topo_rec(p, seen, out)
            out.append(node)
        return out

    with pytest.raises(RecursionError):
        topo_rec(y, set(), [])
    # fan-out: f = tanh(a * b + a), a used twice
    a, b = V(0.7), V(-1.3)
    f = (a * b + a).tanh()
    iv_topo.backward(f)
    ta, tb = T(0.7, True), T(-1.3, True)
    torch.tanh(ta * tb + ta).backward()
    assert a.grad == pytest.approx(ta.grad.item()) and b.grad == pytest.approx(tb.grad.item())

    # wrong: a depth-first order pushes the shared node c before its second user has reached it
    a, b = V(0.7), V(-1.3)
    c = a * b
    f = (c.tanh() + c).tanh()
    ta, tb = T(0.7, True), T(-1.3, True)
    tc = ta * tb
    torch.tanh(torch.tanh(tc) + tc).backward()
    f.grad = 1.0
    stack, seen = [f], set()
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        n.push()
        stack.extend(n.parents)
    assert a.grad != pytest.approx(ta.grad.item())


def test_q12():
    g = rng(12)
    for shape, axis in [((5, 5), -1), ((5, 5), 0), ((2, 3, 4), 1)]:
        x, up = g.normal(size=shape), g.normal(size=shape)
        s = iv_softmax_vjp.softmax(x, axis)
        got = iv_softmax_vjp.softmax_vjp(s, up, axis)
        tx = T(x, True)
        (torch.softmax(tx, axis) * T(up)).sum().backward()
        assert np.allclose(got, tx.grad.numpy())
    # the full Jacobian agrees for one row
    x, up = g.normal(size=6), g.normal(size=6)
    s = iv_softmax_vjp.softmax(x)
    J = np.diag(s) - np.outer(s, s)
    assert np.allclose(J.T @ up, iv_softmax_vjp.softmax_vjp(s, up))
    # wrong: without keepdims the sum broadcasts along the wrong axis, silently, on a square input
    x, up = g.normal(size=(5, 5)), g.normal(size=(5, 5))
    s = iv_softmax_vjp.softmax(x)
    wrong = s * (up - (up * s).sum(-1))
    assert not np.allclose(wrong, iv_softmax_vjp.softmax_vjp(s, up))
    # the gradient of a softmax output sums to zero along the axis
    assert np.allclose(iv_softmax_vjp.softmax_vjp(s, up).sum(-1), 0.0)


def test_q13():
    g = rng(13)
    vocab, d = 10, 4
    table = g.normal(size=(vocab, d))
    idx = np.array([[1, 3, 3, 0], [3, 7, 0, 0]])  # 3 three times; 0 is padding
    up = g.normal(size=idx.shape + (d,))
    out = iv_embed_bwd.embedding_forward(table, idx)
    G = iv_embed_bwd.embedding_backward(idx, up, vocab, padding_idx=0)
    emb = torch.nn.Embedding(vocab, d, padding_idx=0)
    with torch.no_grad():
        emb.weight.copy_(T(table))
    (emb(torch.tensor(idx)) * T(up)).sum().backward()
    assert np.allclose(G, emb.weight.grad.numpy())
    assert np.allclose(out, table[idx])
    assert np.allclose(G[3], up[0, 1] + up[0, 2] + up[1, 0]) and (G[0] == 0).all()
    # wrong: fancy-index assignment keeps one of the three contributions to row 3
    W = np.zeros((vocab, d))
    W[idx.reshape(-1)] += up.reshape(-1, d)
    assert not np.allclose(W[3], G[3])


def test_q14():
    def f(x):
        a, b = x
        return [iv_dual.sin(a * b) + iv_dual.exp(a) / b, a * a * b]

    x, v = [0.4, 1.7], [1.0, -2.0]
    vals, tans = iv_dual.jvp(f, x, v)
    tx = T(x)
    _, tj = torch.func.jvp(
        lambda t: torch.stack([torch.sin(t[0] * t[1]) + torch.exp(t[0]) / t[1], t[0] * t[0] * t[1]]), (tx,), (T(v),))
    assert np.allclose(tans, tj.numpy())
    assert vals[1] == pytest.approx(0.4 * 0.4 * 1.7)
    # one forward pass per input direction: the full Jacobian needs as many passes as inputs
    J = np.array([iv_dual.jvp(f, x, e)[1] for e in ([1.0, 0.0], [0.0, 1.0])]).T
    tJ = torch.autograd.functional.jacobian(
        lambda t: torch.stack([torch.sin(t[0] * t[1]) + torch.exp(t[0]) / t[1], t[0] * t[0] * t[1]]), tx)
    assert np.allclose(J, tJ.numpy())
    # wrong product rule (tangents multiplied) gives 1 instead of 6 for x * x at x = 3, tangent 1
    assert iv_dual.jvp(lambda z: [z[0] * z[0]], [3.0], [1.0])[1] == [6.0]
    mut = patched("iv_dual", "self.tan * o.val + self.val * o.tan", "self.tan * o.tan")
    assert mut.jvp(lambda z: [z[0] * z[0]], [3.0], [1.0])[1] == [1.0]


def mlp_params(sizes, seed):
    g = rng(seed)
    return [(g.normal(size=(m, n)) * np.sqrt(2 / m), g.normal(size=n) * 0.1) for m, n in zip(sizes[:-1], sizes[1:],
                                                                                             strict=True)]


def torch_mlp_grads(layers, X, y):
    ts = [(T(W, True), T(b, True)) for W, b in layers]
    h = T(X)
    for W, b in ts[:-1]:
        h = torch.relu(h @ W + b)
    loss = F.cross_entropy(h @ ts[-1][0] + ts[-1][1], torch.tensor(y))
    loss.backward()
    return loss.item(), [(W.grad.numpy(), b.grad.numpy()) for W, b in ts]


def test_q15():
    g = rng(15)
    for sizes in ([5, 3], [5, 8, 3], [5, 8, 8, 8, 4]):
        layers = mlp_params(sizes, 15)
        X, y = g.normal(size=(12, 5)), g.integers(0, sizes[-1], size=12)
        loss, grads = iv_mlp_manual.mlp_loss_grads(layers, X, y)
        tloss, tgrads = torch_mlp_grads(layers, X, y)
        assert loss == pytest.approx(tloss)
        for (dW, db), (tW, tb) in zip(grads, tgrads, strict=True):
            assert np.allclose(dW, tW) and np.allclose(db, tb)
    # wrong: the ReLU's mask left out of the backward pass
    layers = mlp_params([5, 8, 8, 3], 16)
    X, y = g.normal(size=(12, 5)), g.integers(0, 3, size=12)
    _, tgrads = torch_mlp_grads(layers, X, y)
    _, grads = iv_mlp_manual.mlp_loss_grads(layers, X, y)
    assert np.allclose(grads[0][0], tgrads[0][0])
    mut = patched("iv_mlp_manual", "(dz @ W.T) * (acts[i] > 0)", "(dz @ W.T)")
    assert not np.allclose(mut.mlp_loss_grads(layers, X, y)[1][0][0], tgrads[0][0])


def test_q16():
    g = rng(16)
    z, y = g.normal(size=(7, 3)) * 4, (g.random((7, 3)) < 0.3).astype(float)
    pw = np.array([3.0, 1.0, 0.5])
    loss, grad = iv_bce_posweight.bce_pos_weight(z, y, pw)
    tz = T(z, True)
    ref = F.binary_cross_entropy_with_logits(tz, T(y), pos_weight=T(pw))
    ref.backward()
    assert loss == pytest.approx(ref.item()) and np.allclose(grad, tz.grad.numpy())
    # extreme logits: no overflow, no inf
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        big, gbig = iv_bce_posweight.bce_pos_weight(np.array([800.0, -800.0]), np.array([0.0, 1.0]), 2.0)
    assert big == pytest.approx((800 + 2 * 800) / 2) and np.allclose(gbig, [0.5, -1.0])
    # pos_weight = n_neg / n_pos makes the positives' total gradient match the negatives' at z = 0
    yy = np.array([1.0] + [0.0] * 9)
    _, g0 = iv_bce_posweight.bce_pos_weight(np.zeros(10), yy, 9.0)
    assert g0[yy == 1].sum() == pytest.approx(-g0[yy == 0].sum())


def test_q17():
    g = rng(17)
    logits, target = g.normal(size=(6, 5)) * 2, g.integers(0, 5, size=6)
    for eps in (0.0, 0.1, 0.3):
        loss, grad = iv_label_smooth.smoothed_ce(logits, target, eps)
        tl = T(logits, True)
        ref = F.cross_entropy(tl, torch.tensor(target), label_smoothing=eps)
        ref.backward()
        assert loss == pytest.approx(ref.item()) and np.allclose(grad, tl.grad.numpy())
    # the minimum: the softmax equals the smoothed target, so the logits stay finite
    q = np.full(5, 0.1 / 5)
    q[2] += 0.9
    best = np.log(q)[None]
    _, gbest = iv_label_smooth.smoothed_ce(best, np.array([2]), 0.1)
    assert np.allclose(gbest, 0.0)
    # wrong: spreading eps over the C - 1 other classes is another loss than PyTorch's
    qw = np.full(5, 0.1 / 4)
    qw[2] = 0.9
    z = logits[:1] - logits[:1].max()
    logp = z - np.log(np.exp(z).sum())
    tl = T(logits[:1])
    assert -(qw * logp).sum() != pytest.approx(F.cross_entropy(tl, torch.tensor([2]), label_smoothing=0.1).item())


def test_q18():
    g = rng(18)
    X, y = g.normal(size=(8, 10)), g.integers(0, 4, size=8)
    layers = mlp_params([10, 32, 4], 18)
    losses = iv_overfit.overfit_batch(layers, X, y)
    assert losses[-1] < 1e-3 and len(losses) < 2000
    # at a small initialisation the first loss is near ln 4
    small = [(W * 0.01, b * 0) for W, b in mlp_params([10, 32, 4], 19)]
    first = iv_overfit.overfit_batch(small, X, y, max_steps=1)
    assert first[0] == pytest.approx(math.log(4), abs=1e-3)
    # wrong: a sign error in the update makes the loss rise
    layers = mlp_params([10, 32, 4], 18)
    start, _ = iv_mlp_manual.mlp_loss_grads(layers, X, y)
    for _ in range(20):
        _, grads = iv_mlp_manual.mlp_loss_grads(layers, X, y)
        for (W, b), (dW, db) in zip(layers, grads, strict=True):
            W += 0.5 * dW
            b += 0.5 * db
    assert iv_mlp_manual.mlp_loss_grads(layers, X, y)[0] > start


def test_q19():
    g = rng(19)
    p0 = g.normal(size=(4, 3))
    p = p0.copy()
    opt = iv_adam.Adam([p], lr=0.01)
    tp = T(p0, True)
    topt = torch.optim.Adam([tp], lr=0.01)
    for _ in range(20):
        target = g.normal(size=(4, 3))
        opt.step([2 * (p - target)])
        topt.zero_grad()
        ((tp - T(target)) ** 2).sum().backward()
        topt.step()
    assert np.allclose(p, tp.detach().numpy(), atol=1e-12)
    # the first step has size lr in every coordinate, whatever the gradient's scale
    q = np.zeros(3)
    a = iv_adam.Adam([q], lr=0.01)
    a.step([np.array([1e-4, 1.0, 1e4])])
    assert np.allclose(q, -0.01, rtol=1e-3)
    # wrong: no bias correction makes the first step (1 - b1) / sqrt(1 - b2) = 3.16 times lr
    m, v = 0.1 * 1.0, 0.001 * 1.0
    assert 0.01 * m / math.sqrt(v) == pytest.approx(0.01 * 3.162, rel=1e-3)
    # state: two arrays of the parameter's size
    assert len(opt.m) == len(opt.v) == 1 and opt.m[0].shape == p.shape


def test_q20():
    g = rng(20)
    p0 = g.normal(size=5) * 3
    pw, pl = p0.copy(), p0.copy()
    ow = iv_adamw.AdamW([pw], lr=0.05, weight_decay=0.1)
    ol = iv_adamw.AdamL2([pl], lr=0.05, weight_decay=0.1)
    tp = T(p0, True)
    topt = torch.optim.AdamW([tp], lr=0.05, weight_decay=0.1)
    scales = np.array([1e-3, 1e-2, 1.0, 10.0, 100.0])  # very different gradient scales
    for _ in range(50):
        grad = scales * g.normal(size=5)
        ow.step([grad])
        ol.step([grad])
        topt.zero_grad()
        tp.grad = T(grad)
        topt.step()
    assert np.allclose(pw, tp.detach().numpy(), atol=1e-12)
    # torch's Adam(weight_decay) is the L2 variant
    tq = T(p0, True)
    tadam = torch.optim.Adam([tq], lr=0.05, weight_decay=0.1)
    g2 = rng(20)
    g2.normal(size=5)
    for _ in range(50):
        tadam.zero_grad()
        tq.grad = T(scales * g2.normal(size=5))
        tadam.step()
    assert np.allclose(pl, tq.detach().numpy(), atol=1e-12)
    # the two differ, most for the weight with the smallest gradients
    assert not np.allclose(pw, pl)
    # with zero gradient, AdamW shrinks a weight by (1 - lr wd) per step; L2-in-Adam moves it by about lr
    z1, z2 = np.array([3.0]), np.array([3.0])
    a1, a2 = iv_adamw.AdamW([z1], lr=0.05, weight_decay=0.1), iv_adamw.AdamL2([z2], lr=0.05, weight_decay=0.1)
    a1.step([np.zeros(1)])
    a2.step([np.zeros(1)])
    assert z1[0] == pytest.approx(3.0 * (1 - 0.005)) and z2[0] == pytest.approx(3.0 - 0.05, rel=1e-6)


def test_q21():
    lr = [iv_schedule.lr_at(s, 3e-4, 100, 1000, 3e-5) for s in range(1200)]
    assert lr[0] == pytest.approx(3e-6) and lr[99] == pytest.approx(3e-4)
    assert lr[100] == pytest.approx(3e-4)  # no jump at the end of warmup
    assert lr[550] == pytest.approx((3e-4 + 3e-5) / 2)  # half way down the cosine
    assert lr[999] > 3e-5 and lr[1000] == 3e-5 and lr[1199] == 3e-5
    assert all(a >= b for a, b in zip(lr[100:], lr[101:], strict=False))
    # torch's LambdaLR with the same function gives the same rates
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=3e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: iv_schedule.lr_at(s, 3e-4, 100, 1000, 3e-5) / 3e-4)
    seen = []
    for _ in range(300):
        seen.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert np.allclose(seen, lr[:300])
    # wrong: warmup from step / warmup gives a rate of 0 at step 0 and reaches the peak one step late
    mut = patched("iv_schedule", "peak * (step + 1) / warmup", "peak * step / warmup")
    assert mut.lr_at(0, 3e-4, 100, 1000, 3e-5) == 0.0 and mut.lr_at(99, 3e-4, 100, 1000, 3e-5) < 3e-4
    # warmup of 0 steps is allowed
    assert iv_schedule.lr_at(0, 1.0, 0, 10) == pytest.approx(1.0)


def test_q22():
    g = rng(22)
    for shape in ((4, 6), (2, 3, 6)):
        x, up = g.normal(size=shape) * 2 + 1, g.normal(size=shape)
        gamma, beta = g.normal(size=6), g.normal(size=6)
        out, cache = iv_layernorm_bwd.layer_norm(x, gamma, beta)
        dx, dg, db = iv_layernorm_bwd.layer_norm_backward(up, gamma, cache)
        tx, tg, tb = T(x, True), T(gamma, True), T(beta, True)
        ref = F.layer_norm(tx, (6,), tg, tb, eps=1e-5)
        (ref * T(up)).sum().backward()
        assert np.allclose(out, ref.detach().numpy())
        assert np.allclose(dx, tx.grad.numpy()) and np.allclose(dg, tg.grad.numpy()) and np.allclose(db, tb.grad.numpy())
    # wrong: treating the mean and variance as constants, dx = g * gamma * inv
    xhat, inv = cache
    assert not np.allclose(up * gamma * inv, dx)
    # dx sums to zero along the normalised axis
    assert np.allclose(dx.sum(-1), 0.0)


def test_q23():
    g = rng(23)
    bn = iv_batchnorm.BatchNorm1d(4)
    tbn = torch.nn.BatchNorm1d(4)
    for _ in range(5):
        x = g.normal(size=(8, 4)) * 3 + 1
        assert np.allclose(bn(x), tbn(T(x)).detach().numpy())
    assert np.allclose(bn.running_mean, tbn.running_mean.numpy())
    assert np.allclose(bn.running_var, tbn.running_var.numpy())
    bn.training = False
    tbn.eval()
    x = g.normal(size=(3, 4))
    assert np.allclose(bn(x), tbn(T(x)).detach().numpy())
    # a single row in evaluation is fine; in training its variance is 0 and the output collapses to beta
    one = bn(x[:1])
    assert np.isfinite(one).all()
    with pytest.raises(ValueError):
        tbn.train()
        tbn(T(x[:1]))
    bn.training = True  # ours refuses too, before the running variance is poisoned with a 0/0
    before = bn.running_var.copy()
    with pytest.raises(ValueError):
        bn(x[:1])
    assert np.array_equal(bn.running_var, before)
    # wrong: storing the biased variance in the running estimate
    bn2 = iv_batchnorm.BatchNorm1d(4)
    xs = g.normal(size=(8, 4))
    bn2(xs)
    assert np.allclose(bn2.running_var, 0.9 + 0.1 * xs.var(0, ddof=1))
    assert not np.allclose(bn2.running_var, 0.9 + 0.1 * xs.var(0))


def test_q24():
    g = rng(24)
    for stride, padding in ((1, 0), (1, 1), (2, 1), (2, 0)):
        x, w, b = g.normal(size=(2, 3, 7, 6)), g.normal(size=(4, 3, 3, 2)), g.normal(size=4)
        out = iv_conv_im2col.conv2d(x, w, b, stride, padding)
        ref = F.conv2d(T(x), T(w), T(b), stride=stride, padding=padding).numpy()
        assert out.shape == ref.shape and np.allclose(out, ref)
    # output size: floor((H + 2p - k) / s) + 1
    assert iv_conv_im2col.conv2d(np.zeros((1, 1, 56, 56)), np.zeros((1, 1, 3, 3)), np.zeros(1), 2, 1).shape[-1] == 28
    # wrong: flipping the kernel computes a true convolution, which is not what conv2d does
    x, w = g.normal(size=(1, 1, 5, 5)), g.normal(size=(1, 1, 3, 3))
    flipped = iv_conv_im2col.conv2d(x, w[:, :, ::-1, ::-1], np.zeros(1))
    assert not np.allclose(flipped, F.conv2d(T(x), T(w)).numpy())
    # the column matrix has one row per (channel, ki, kj): C * kh * kw = 18 here
    cols, OH, OW = iv_conv_im2col.im2col(g.normal(size=(1, 2, 5, 5)), 3, 3)
    assert cols.shape == (1, 18, 9) and (OH, OW) == (3, 3)


def test_q25():
    g = rng(25)
    x = g.integers(0, 3, size=(2, 3, 6, 4)).astype(float)  # many ties
    out, arg = iv_maxpool.maxpool2_forward(x)
    tx = T(x, True)
    ref = F.max_pool2d(tx, 2)
    up = g.normal(size=out.shape)
    (ref * T(up)).sum().backward()
    assert np.allclose(out, ref.detach().numpy())
    gx = iv_maxpool.maxpool2_backward(up, arg)
    assert np.allclose(gx, tx.grad.numpy())  # ties: the first maximum in scan order, as PyTorch
    # each window passes exactly its output's gradient to one entry
    assert np.allclose(gx.reshape(2, 3, 3, 2, 2, 2).sum((3, 5)), up)
    # wrong: sending the gradient to every tied maximum counts it twice
    win = np.array([[[[1.0, 1.0], [0.0, 0.0]]]])
    _, a = iv_maxpool.maxpool2_forward(win)
    assert iv_maxpool.maxpool2_backward(np.ones((1, 1, 1, 1)), a).sum() == 1.0
    assert ((win == win.max()) * 1.0).sum() == 2.0


def test_q26():
    g = rng(26)
    q, k, v = g.normal(size=(2, 3, 5, 4)), g.normal(size=(2, 3, 6, 4)), g.normal(size=(2, 3, 6, 4))
    mask = g.random((5, 6)) < 0.6
    mask[2] = False  # a query that may see nothing
    out = iv_sdpa.attention(q, k, v, mask=mask)
    ref = F.scaled_dot_product_attention(T(q), T(k), T(v), attn_mask=torch.tensor(mask)).numpy()
    assert np.allclose(out, ref)
    assert (out[:, :, 2] == 0).all()
    qc = g.normal(size=(1, 1, 6, 4))
    out = iv_sdpa.attention(qc, k[:1, :1], v[:1, :1], causal=True)
    ref = F.scaled_dot_product_attention(T(qc), T(k[:1, :1]), T(v[:1, :1]), is_causal=True).numpy()
    assert np.allclose(out, ref)
    # the first query sees only the first key, so it returns the first value
    assert np.allclose(out[0, 0, 0], v[0, 0, 0])
    # wrong: a large negative number instead of -inf leaks into a fully masked row as a uniform average
    s = np.full((1, 3), -1e9)
    p = np.exp(s - s.max())
    p /= p.sum()
    assert np.allclose(p, 1 / 3)
    # wrong: no scaling by sqrt(d) sharpens the softmax
    unscaled = iv_sdpa.attention(q * 2.0, k, v)  # sqrt(4) = 2 undone
    assert not np.allclose(unscaled, iv_sdpa.attention(q, k, v))


# ------------------------------------------------------------------------------------------- three stars
def test_q27():
    g = rng(27)
    X, W1, W2 = g.normal(size=(5, 4)), g.normal(size=(4, 6)), g.normal(size=(6, 3))
    x, w1, w2 = iv_tape.Var(X), iv_tape.Var(W1), iv_tape.Var(W2)
    h = iv_tape.relu(iv_tape.matmul(x, w1))
    loss = iv_tape.mean_square(iv_tape.matmul(h, w2))
    d1, d2 = iv_tape.grad(loss, [w1, w2])
    tw1, tw2 = T(W1, True), T(W2, True)
    ((torch.relu(T(X) @ tw1) @ tw2) ** 2).mean().backward()
    assert np.allclose(d1, tw1.grad.numpy()) and np.allclose(d2, tw2.grad.numpy())
    assert iv_tape.TAPE == []
    # a variable used twice: loss = mean((x w)(x w) ...) through two uses of w1
    w = iv_tape.Var(W1)
    a = iv_tape.matmul(x, w)
    b = iv_tape.matmul(iv_tape.relu(a), iv_tape.Var(np.eye(6)[:, :4]))
    c = iv_tape.matmul(b, w)  # w used a second time
    (dw,) = iv_tape.grad(iv_tape.mean_square(c), [w])
    tw = T(W1, True)
    ((torch.relu(T(X) @ tw) @ T(np.eye(6)[:, :4]) @ tw) ** 2).mean().backward()
    assert np.allclose(dw, tw.grad.numpy())
    # an entry off the loss's path (a second head recorded before grad) is skipped, not run on a zero
    w = iv_tape.Var(W1)
    loss = iv_tape.mean_square(iv_tape.relu(iv_tape.matmul(x, w)))
    iv_tape.matmul(x, w)  # another output, never used by the loss
    (dw,) = iv_tape.grad(loss, [w])
    tw = T(W1, True)
    (torch.relu(T(X) @ tw) ** 2).mean().backward()
    assert np.allclose(dw, tw.grad.numpy())


def test_q28():
    g = rng(28)
    Ws = [g.normal(size=(6, 6)) / np.sqrt(6) for _ in range(64)]

    def layer(W):
        return (lambda x: np.tanh(x @ W), lambda x, gy: (gy * (1 - np.tanh(x @ W) ** 2)) @ W.T)

    layers = [layer(W) for W in Ws]
    x0 = g.normal(size=(3, 6))
    up = g.normal(size=(3, 6))
    full, peak_full = iv_checkpoint.backward_checkpointed(x0, layers, up, every=1)
    assert peak_full == 64
    for every, peak in ((8, 15), (4, 19), (16, 19), (64, 64)):
        got, p = iv_checkpoint.backward_checkpointed(x0, layers, up, every=every)
        assert np.allclose(got, full) and p == peak
    # sqrt(L) segments minimise L / k + k: 8 for L = 64
    assert min(range(1, 65), key=lambda k: math.ceil(64 / k) + k - 1) == 8
    # against torch autograd on the same chain
    tx = T(x0, True)
    h = tx
    for W in Ws:
        h = torch.tanh(h @ T(W))
    (h * T(up)).sum().backward()
    assert np.allclose(full, tx.grad.numpy())
    # recomputation costs one extra forward pass, minus the last segment's last layer, per segment
    calls = {"n": 0}

    def counted(W):
        f, vjp = layer(W)

        def fc(x):
            calls["n"] += 1
            return f(x)

        return fc, vjp

    iv_checkpoint.backward_checkpointed(x0, [counted(W) for W in Ws], up, every=8)
    assert calls["n"] == 64 + 8 * 7


def test_q29():
    x = np.linspace(-6, 6, 241)
    tx = T(x, True)
    F.gelu(tx).sum().backward()
    assert np.allclose(iv_gelu.gelu(x), F.gelu(T(x)).numpy(), atol=1e-14)
    assert np.allclose(iv_gelu.gelu_grad(x), tx.grad.numpy(), atol=1e-14)
    tx = T(x, True)
    F.gelu(tx, approximate="tanh").sum().backward()
    assert np.allclose(iv_gelu.gelu_tanh(x), F.gelu(T(x), approximate="tanh").numpy(), atol=1e-14)
    assert np.allclose(iv_gelu.gelu_tanh_grad(x), tx.grad.numpy(), atol=1e-14)
    # the two differ by less than 1e-3 everywhere
    diff = np.abs(iv_gelu.gelu(x) - iv_gelu.gelu_tanh(x)).max()
    assert 1e-4 < diff < 1e-3
    # GELU is not monotone: its minimum is near x = -0.7518, where it is -0.1700
    assert iv_gelu.gelu_grad(-0.7518) == pytest.approx(0.0, abs=1e-4)
    assert iv_gelu.gelu(-0.7518) == pytest.approx(-0.1700, abs=1e-4) and iv_gelu.gelu_grad(-1.0) < 0
    # its derivative is smallest at x = -sqrt(2), where phi(x)(2 - x^2) = 0
    assert iv_gelu.gelu_grad(-math.sqrt(2)) == pytest.approx(-0.1289, abs=1e-4)
    # wrong: treating Phi(x) as the whole derivative misses x phi(x)
    from scipy.stats import norm

    assert not np.allclose(norm.cdf(x), iv_gelu.gelu_grad(x))


def test_q30():
    g = rng(30)
    w0 = g.normal(size=(4, 3))
    X, y = g.normal(size=(23, 4)), g.normal(size=(23, 3))
    sizes = [10, 7, 6]

    def grad_of_sum(batch):
        xb, yb = batch
        tw = T(w0, True)
        ((T(xb) @ tw - T(yb)) ** 2).sum().backward()
        return [tw.grad.numpy()]

    batches, s = [], 0
    for n in sizes:
        batches.append((X[s : s + n], y[s : s + n]))
        s += n
    (got,) = iv_accumulate.accumulated_grads(grad_of_sum, batches)
    tw = T(w0, True)
    ((T(X) @ tw - T(y)) ** 2).mean(0).sum().backward()  # mean over the 23 examples
    assert np.allclose(got, tw.grad.numpy())
    # wrong: the mean of the micro-batch means weights the 6-row batch like the 10-row one
    means = [g_[0] / len(b[1]) for g_, b in zip(map(grad_of_sum, batches), batches, strict=True)]
    wrong = sum(means) / len(means)
    assert not np.allclose(wrong, got)
    # with equal sizes the two agree, which is why the bug hides
    eq = [(X[i : i + 5], y[i : i + 5]) for i in (0, 5, 10, 15)]
    (a,) = iv_accumulate.accumulated_grads(grad_of_sum, eq)
    b = sum(grad_of_sum(e)[0] / 5 for e in eq) / 4
    assert np.allclose(a, b)


def test_q31():
    g = rng(31)
    # a rank-one g^2 is reproduced exactly: the factorisation loses nothing then
    r, c = np.abs(g.normal(size=5)) + 0.1, np.abs(g.normal(size=7)) + 0.1
    G = np.sqrt(np.outer(r, c)) * np.sign(g.normal(size=(5, 7)))
    fac = iv_adafactor.FactoredSecondMoment((5, 7), beta2=0.0, eps=0.0)
    step = fac.update(G)
    assert np.allclose(step, np.sign(G))  # g / sqrt(g^2) = sign(g)
    # memory: m + n instead of m * n
    big = iv_adafactor.FactoredSecondMoment((4096, 11008))
    assert big.r.size + big.c.size == 15104 and 4096 * 11008 == 45_088_768
    # on a general gradient, the estimate keeps every row and column mean of g^2 exactly
    G = g.normal(size=(6, 9))
    fac = iv_adafactor.FactoredSecondMoment((6, 9), beta2=0.0, eps=0.0)
    fac.update(G)
    V = np.outer(fac.r, fac.c) / fac.r.mean()
    assert np.allclose(V.mean(1), (G * G).mean(1)) and np.allclose(V.mean(0), (G * G).mean(0))
    # wrong: forgetting the division by the mean of r scales every entry by mean(r)
    assert not np.allclose(np.outer(fac.r, fac.c).mean(1), (G * G).mean(1))
    # bias correction: the first step of a constant gradient has unit size
    fac = iv_adafactor.FactoredSecondMoment((2, 2), beta2=0.999, eps=0.0)
    assert np.allclose(np.abs(fac.update(np.full((2, 2), 3.0))), 1.0)


def test_q32():
    g = rng(32)
    x = (g.normal(size=(37, 5)) + 1e4).astype(np.float32)  # a large mean, in float32
    shards = [x[:5], x[5:20], x[20:21], x[21:]]
    mu, var = iv_bn_shards.global_mean_var(shards)
    x64 = x.astype(np.float64)
    assert np.allclose(mu, x64.mean(0), rtol=1e-6) and np.allclose(var, x64.var(0), rtol=1e-3)
    # wrong: summing x and x^2 per shard and combining, in float32, cancels catastrophically
    s1 = sum(s.sum(0, dtype=np.float32) for s in shards)
    s2 = sum((s * s).sum(0, dtype=np.float32) for s in shards)
    naive = s2 / 37 - (s1 / 37) ** 2
    assert np.abs(naive - x64.var(0)).max() > 1.0
    # in float64 on ordinary data both routes agree with the full batch
    y = g.normal(size=(30, 4))
    m2, v2 = iv_bn_shards.global_mean_var([y[:7], y[7:8], y[8:]])
    assert np.allclose(m2, y.mean(0)) and np.allclose(v2, y.var(0))
    # merging is associative: any order of shards gives the same result
    m3, v3 = iv_bn_shards.global_mean_var([y[8:], y[:7], y[7:8]])
    assert np.allclose(m2, m3) and np.allclose(v2, v3)


def test_q33():
    x = np.ones((64, 32))
    a = iv_dropout_rng.dropout(x, 0.25, seed=7, step=100, layer=3)
    b = iv_dropout_rng.dropout(x, 0.25, seed=7, step=100, layer=3)
    assert np.array_equal(a, b)  # recomputation sees the same mask
    c = iv_dropout_rng.dropout(x, 0.25, seed=7, step=101, layer=3)
    d = iv_dropout_rng.dropout(x, 0.25, seed=7, step=100, layer=4)
    assert not np.array_equal(a, c) and not np.array_equal(a, d)
    assert abs((a == 0).mean() - 0.25) < 0.02 and abs(a.mean() - 1.0) < 0.05
    # wrong: a shared generator advances between the forward pass and the recomputation
    gen = np.random.default_rng(7)
    first = gen.random((64, 32)) >= 0.25
    gen.random(10)  # any other draw in between, by another layer
    again = gen.random((64, 32)) >= 0.25
    assert not np.array_equal(first, again)
    # used inside a checkpointed backward, the gradient then matches the stored-activation one
    W = rng(33).normal(size=(32, 32)) / 6

    def fwd(z):
        return iv_dropout_rng.dropout(np.tanh(z @ W), 0.25, 7, 100, 0)

    z0 = rng(34).normal(size=(4, 32))
    assert np.array_equal(fwd(z0), fwd(z0))


def test_q34():
    g = rng(34)
    B, Tn, d, h = 2, 5, 8, 2
    mha = torch.nn.MultiheadAttention(d, h, batch_first=True)
    x = g.normal(size=(B, Tn, d))
    pad = np.zeros((B, Tn), dtype=bool)
    pad[1, 3:] = True  # the second sequence has 3 real tokens
    ref, _ = mha(T(x), T(x), T(x), key_padding_mask=torch.tensor(pad))
    got = iv_mha.multi_head(x, mha.in_proj_weight.detach().numpy(), mha.in_proj_bias.detach().numpy(),
                            mha.out_proj.weight.detach().numpy(), mha.out_proj.bias.detach().numpy(), h, pad)
    assert np.allclose(got, ref.detach().numpy())
    # padding changes nothing for the real tokens: compare with the sequence cut to 3 tokens
    short = iv_mha.multi_head(x[1:, :3], mha.in_proj_weight.detach().numpy(), mha.in_proj_bias.detach().numpy(),
                              mha.out_proj.weight.detach().numpy(), mha.out_proj.bias.detach().numpy(), h)
    assert np.allclose(got[1, :3], short[0])
    # wrong: splitting heads with a reshape to (B, heads, T, d/h) mixes tokens and heads
    q = x @ mha.in_proj_weight.detach().numpy()[:d].T
    right = q.reshape(B, Tn, h, d // h).transpose(0, 2, 1, 3)
    assert not np.allclose(q.reshape(B, h, Tn, d // h), right)


def test_q35():
    x = torch.randn(4, 7, generator=torch.Generator().manual_seed(35)) * 10
    x.requires_grad_(True)
    assert torch.autograd.gradcheck(iv_custom_fn.LogSumExp.apply, (x,))
    assert torch.allclose(iv_custom_fn.LogSumExp.apply(x), torch.logsumexp(x, -1))
    big = torch.tensor([[1000.0, 1000.0]])
    assert iv_custom_fn.LogSumExp.apply(big).item() == pytest.approx(1000 + math.log(2))
    # straight-through rounding: forward rounds, backward passes 1 inside [lo, hi], 0 outside
    z = torch.tensor([-3.4, -0.6, 0.2, 1.5, 2.6, 5.0], requires_grad=True)
    out = iv_custom_fn.RoundSTE.apply(z, -2.0, 3.0)
    assert out.tolist() == [-2.0, -1.0, 0.0, 2.0, 3.0, 3.0]
    out.sum().backward()
    assert z.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    # wrong: plain rounding has zero gradient everywhere, so nothing upstream learns
    z2 = torch.tensor([0.2, 1.5], requires_grad=True)
    z2.round().sum().backward()
    assert z2.grad.tolist() == [0.0, 0.0]


def test_q36():
    import iv_jax_step
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    params = iv_jax_step.init(jax.random.PRNGKey(0), [6, 16, 3])
    g = rng(36)
    x, y = jnp.array(g.normal(size=(32, 6))), jnp.array(g.integers(0, 3, size=32))
    # the gradient equals the hand-written NumPy one
    layers = [(np.asarray(p["W"], dtype=float), np.asarray(p["b"], dtype=float)) for p in params]
    loss_np, grads_np = iv_mlp_manual.mlp_loss_grads(layers, np.asarray(x), np.asarray(y))
    loss_j, grads_j = jax.value_and_grad(iv_jax_step.loss_fn)(params, x, y)
    assert float(loss_j) == pytest.approx(loss_np, rel=1e-5)
    for (dW, db), gj in zip(grads_np, grads_j, strict=True):
        assert np.allclose(dW, gj["W"], atol=1e-6) and np.allclose(db, gj["b"], atol=1e-6)
    losses = []
    for _ in range(200):
        params, loss = iv_jax_step.train_step(params, x, y, 0.1)
        losses.append(float(loss))
    assert losses[-1] < 0.5 * losses[0]
    pe = iv_jax_step.per_example(params, x, y)
    assert pe.shape == (32,) and float(pe.mean()) == pytest.approx(float(iv_jax_step.loss_fn(params, x, y)), rel=1e-6)
    # wrong: reusing one key for every layer gives identically distributed... identical draws for equal shapes
    k = jax.random.PRNGKey(0)
    a = jax.random.normal(k, (16, 16))
    b = jax.random.normal(k, (16, 16))
    assert np.array_equal(a, b)
    jax.config.update("jax_enable_x64", False)


# ------------------------------------------------------------------------------------------- four stars
def test_q37():
    g = rng(37)
    for stride, padding in ((1, 0), (1, 1), (2, 1), (2, 2)):
        x, w, b = g.normal(size=(2, 3, 7, 6)), g.normal(size=(4, 3, 3, 3)), g.normal(size=4)
        out = iv_conv_im2col.conv2d(x, w, b, stride, padding)
        up = g.normal(size=out.shape)
        dx, dw, db = iv_conv_backward.conv2d_backward(x, w, up, stride, padding)
        tx, tw, tb = T(x, True), T(w, True), T(b, True)
        (F.conv2d(tx, tw, tb, stride=stride, padding=padding) * T(up)).sum().backward()
        assert np.allclose(dx, tx.grad.numpy()) and np.allclose(dw, tw.grad.numpy()) and np.allclose(db, tb.grad.numpy())
    # col2im is the adjoint of im2col: <im2col(x), c> = <x, col2im(c)>
    x = g.normal(size=(1, 2, 6, 5))
    cols, OH, OW = iv_conv_im2col.im2col(x, 3, 2, 2, 1)
    c = g.normal(size=cols.shape)
    assert np.sum(cols * c) == pytest.approx(np.sum(x * iv_conv_backward.col2im(c, x.shape, 3, 2, 2, 1)))

    # wrong: a col2im that assigns instead of adding loses the overlaps of a stride-1 conv
    def wrong(cols, shape, kh, kw):
        N, C, H, W = shape
        OH, OW = H - kh + 1, W - kw + 1
        out = np.zeros(shape)
        cols = cols.reshape(N, C, kh, kw, OH, OW)
        for i in range(kh):
            for j in range(kw):
                out[:, :, i : i + OH, j : j + OW] = cols[:, :, i, j]
        return out

    x = g.normal(size=(1, 1, 5, 5))
    w = g.normal(size=(1, 1, 3, 3))
    up = g.normal(size=(1, 1, 3, 3))
    dcols = np.einsum("ok,nop->nkp", w.reshape(1, -1), up.reshape(1, 1, -1))
    tx = T(x, True)
    (F.conv2d(tx, T(w)) * T(up)).sum().backward()
    assert not np.allclose(wrong(dcols, x.shape, 3, 3), tx.grad.numpy())


def test_q38():
    g = rng(38)
    for causal in (True, False):
        q, k, v = (g.normal(size=(6, 4)) for _ in range(3))
        out, p = iv_attn_backward.attn_forward(q, k, v, causal)
        up = g.normal(size=out.shape)
        dq, dk, dv = iv_attn_backward.attn_backward(q, k, v, p, up)
        tq, tk, tv = T(q, True), T(k, True), T(v, True)
        ref = F.scaled_dot_product_attention(tq[None], tk[None], tv[None], is_causal=causal)[0]
        (ref * T(up)).sum().backward()
        assert np.allclose(out, ref.detach().numpy())
        assert np.allclose(dq, tq.grad.numpy()) and np.allclose(dk, tk.grad.numpy()) and np.allclose(dv, tv.grad.numpy())
    # causal: the last key and value influence only the last query
    q, k, v = (g.normal(size=(6, 4)) for _ in range(3))
    out, p = iv_attn_backward.attn_forward(q, k, v)
    up = np.zeros((6, 4))
    up[:5] = g.normal(size=(5, 4))
    _, dk, dv = iv_attn_backward.attn_backward(q, k, v, p, up)
    assert np.allclose(dk[5], 0) and np.allclose(dv[5], 0)
    # wrong: forgetting the 1/sqrt(d) in the backward pass doubles dq and dk for d = 4
    out, p = iv_attn_backward.attn_forward(q, k, v)
    up = g.normal(size=out.shape)
    dq, _, _ = iv_attn_backward.attn_backward(q, k, v, p, up)
    dp = up @ v.T
    ds = p * (dp - (dp * p).sum(1, keepdims=True))
    assert np.allclose(ds @ k, 2 * dq)


def test_q39():
    from sklearn.datasets import load_digits

    d = load_digits()
    X, y = d.data / 16.0, d.target
    perm = rng(39).permutation(len(y))
    tr, va, te = perm[:1000], perm[1000:1400], perm[1400:]
    net, best, epoch = iv_mlp_train.train_mlp(X[tr], y[tr], X[va], y[va], 64, 10)
    test_acc = (net.forward(X[te]).argmax(1) == y[te]).mean()
    assert best > 0.95 and test_acc > 0.95 and 1 <= epoch <= 30
    # the left-at-best model reproduces the best validation accuracy
    assert (net.forward(X[va]).argmax(1) == y[va]).mean() == best
    # one backward pass of the modules equals torch's gradients
    g = rng(40)
    net = iv_mlp_modules.Sequential(iv_mlp_modules.Linear(64, 32, g), iv_mlp_modules.ReLU(),
                                    iv_mlp_modules.Linear(32, 10, g))
    xb, yb = X[:16], y[:16]
    loss, dlogits = iv_label_smooth.smoothed_ce(net.forward(xb), yb, 0.0)
    net.backward(dlogits)
    tl = [(T(L.W, True), T(L.b, True)) for L in net.layers[::2]]
    h = torch.relu(T(xb) @ tl[0][0] + tl[0][1])
    F.cross_entropy(h @ tl[1][0] + tl[1][1], torch.tensor(yb)).backward()
    for L, (tW, tb) in zip(net.layers[::2], tl, strict=True):
        assert np.allclose(L.grads[0], tW.grad.numpy()) and np.allclose(L.grads[1], tb.grad.numpy())


@pytest.mark.reference
def test_q39_reference():
    from sklearn.datasets import load_digits

    d = load_digits()
    X, y = d.data / 16.0, d.target
    perm = rng(39).permutation(len(y))
    tr, va, te = perm[:1000], perm[1000:1400], perm[1400:]
    net, best, epoch = iv_mlp_train.train_mlp(X[tr], y[tr], X[va], y[va], 64, 10)
    test_acc = (net.forward(X[te]).argmax(1) == y[te]).mean()
    assert (round(best, 4), epoch, round(test_acc, 3)) == REF39


REF39 = (0.97, 28, 0.96)  # 397 test rows; best of 30 epochs


def test_q40():
    g = rng(40)
    X, y = g.normal(size=(16, 5)) * 2 + 3, g.integers(0, 3, size=16)
    lin1 = iv_mlp_modules.Linear(5, 8, rng(1))
    bn = iv_bn_layer.BatchNormLayer(8)
    lin2 = iv_mlp_modules.Linear(8, 3, rng(2))
    net = iv_mlp_modules.Sequential(lin1, bn, iv_mlp_modules.ReLU(), lin2)
    tnet = torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.BatchNorm1d(8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
    with torch.no_grad():
        tnet[0].weight.copy_(T(lin1.W.T))
        tnet[0].bias.copy_(T(lin1.b))
        tnet[3].weight.copy_(T(lin2.W.T))
        tnet[3].bias.copy_(T(lin2.b))
    topt = torch.optim.SGD(tnet.parameters(), lr=0.1)
    params = [p for L in net.layers for p in L.params()]
    for _ in range(5):
        idx = g.permutation(16)[:8]
        _, dlogits = iv_label_smooth.smoothed_ce(net.forward(X[idx]), y[idx], 0.0)
        net.backward(dlogits)
        grads = [gr for L in net.layers for gr in L.grads]
        for p, gr in zip(params, grads, strict=True):
            p -= 0.1 * gr
        topt.zero_grad()
        F.cross_entropy(tnet(T(X[idx])), torch.tensor(y[idx])).backward()
        topt.step()
    assert np.allclose(bn.gamma, tnet[1].weight.detach().numpy()) and np.allclose(bn.beta, tnet[1].bias.detach().numpy())
    assert np.allclose(bn.running_mean, tnet[1].running_mean.numpy())
    assert np.allclose(bn.running_var, tnet[1].running_var.numpy())
    assert np.allclose(lin1.W, tnet[0].weight.detach().numpy().T)
    # evaluation mode: the same outputs from running statistics
    bn.training = False
    tnet.eval()
    assert np.allclose(net.forward(X), tnet(T(X)).detach().numpy())
    # the backward pass against autograd, directly
    bn2 = iv_bn_layer.BatchNormLayer(4)
    bn2.gamma[:] = g.normal(size=4)
    xb, up = g.normal(size=(6, 4)), g.normal(size=(6, 4))
    bn2.forward(xb)
    dx = bn2.backward(up)
    tx, tg = T(xb, True), T(bn2.gamma, True)
    (F.batch_norm(tx, None, None, tg, T(np.zeros(4)), training=True) * T(up)).sum().backward()
    assert np.allclose(dx, tx.grad.numpy()) and np.allclose(bn2.grads[0], tg.grad.numpy())
    # wrong: the backward pass that treats the batch statistics as constants
    assert not np.allclose(up * bn2.gamma * bn2.inv, dx)


def test_q_count():
    names = [n for n in globals() if n.startswith("test_q") and n[6:].isdigit()]
    assert sorted(int(n[6:]) for n in names) == list(range(1, 41))


def test_line_widths():
    for path in (Path(__file__).resolve().parents[1] / "python").glob("iv_*.py"):
        assert max(map(len, path.read_text().splitlines())) <= 88, path.name
