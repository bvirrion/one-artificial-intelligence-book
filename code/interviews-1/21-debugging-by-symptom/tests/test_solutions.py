"""Every number printed in the answers to Book 20, chapter 21 (Debugging by Symptom): each symptom is staged in a
seeded run, with its fault and its fix, and the arithmetic behind each diagnosis is checked."""

import copy
import math

import numpy as np
import torch
from scipy import integrate, stats

NONNUMERIC = {}
D64 = torch.float64
CE = torch.nn.functional.cross_entropy


def blobs(n=2000, k=10, d=20, seed=0, sep=2.0):
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(k, d, generator=g, dtype=D64) * sep
    y = torch.randint(0, k, (n,), generator=g)
    return centres[y] + torch.randn(n, d, generator=g, dtype=D64), y


def mlp(seed=0, d=20, k=10, h=256):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(d, h, dtype=D64), torch.nn.ReLU(), torch.nn.Linear(h, k, dtype=D64))


def fit(model, x, y, steps, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for _ in range(steps):
        loss = CE(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
    return hist


def accuracy(model, x, y):
    with torch.no_grad():
        return (model(x).argmax(1) == y).double().mean().item()


def test_q1():
    x, y = blobs()
    model = torch.nn.Linear(20, 10).double()
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    for params in (copy.deepcopy(model).parameters(), model.parameters()):
        opt = torch.optim.SGD(params, lr=0.1)
        for _ in range(100):
            loss = CE(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if params is not None and loss.item() > 2:
            assert f"{loss.item():.4f}" == "2.3026" == f"{math.log(10):.4f}"
    assert round(loss.item(), 3) == 0.026 and round(math.log(2), 4) == 0.6931
    # with a hidden layer, zero initialisation alone freezes the loss on balanced classes
    g = torch.Generator().manual_seed(0)
    xb, yb = torch.randn(200, 20, generator=g, dtype=D64), torch.arange(10).repeat(20)
    mlp = torch.nn.Sequential(torch.nn.Linear(20, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10)).double()
    for p in mlp.parameters():
        torch.nn.init.zeros_(p)
    opt = torch.optim.SGD(mlp.parameters(), lr=0.1)
    seen = set()
    for _ in range(100):
        loss = CE(mlp(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        seen.add(f"{loss.item():.4f}")
    assert seen == {"2.3026"}


def test_q2():
    p = np.array([0.7, 0.2, 0.1])
    assert round(-(p * np.log(p)).sum(), 3) == 0.802
    g = torch.Generator().manual_seed(0)
    y = torch.multinomial(torch.tensor(p), 5000, replacement=True, generator=g)
    freq = torch.bincount(y).double() / 5000
    assert [round(v, 3) for v in freq.tolist()] == [0.701, 0.193, 0.106]
    model = torch.nn.Linear(8, 3).double()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for _ in range(500):
        loss = CE(model(torch.zeros(5000, 8, dtype=D64)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert round(loss.item(), 4) == round(-(freq * freq.log()).sum().item(), 4) == 0.8043
    assert round(math.log(3), 3) == 1.099


def test_q3():
    assert round(255 / math.sqrt(3)) == 147 and round(100 * 2 * stats.norm.sf(3 / (255 / math.sqrt(3)))) == 98
    g = torch.Generator().manual_seed(0)
    x = torch.rand(1000, 784, generator=g, dtype=D64) * 255
    w = torch.randn(784, 256, generator=g, dtype=D64) / math.sqrt(784)
    z = x @ w
    assert round(z.std().item()) == 141 and round(100 * (torch.tanh(z).abs() > 0.995).double().mean().item()) == 98
    zs = (x / 255) @ w
    assert round(zs.std().item(), 2) == 0.55 and (torch.tanh(zs).abs() > 0.995).sum() == 0
    assert round(1 / math.sqrt(3), 2) == 0.58
    assert round(1 - math.tanh(3) ** 2, 2) == 0.01


def test_q4():
    from sklearn.metrics import recall_score, roc_auc_score

    y = np.r_[np.ones(50), np.zeros(950)]
    pred = np.zeros(1000)
    assert (pred == y).mean() == 0.95 and recall_score(y, pred) == 0 and roc_auc_score(y, pred) == 0.5
    assert (np.ones(1000) == y).mean() == 0.05
    scores = np.r_[np.full(50, 0.4), np.full(950, 0.1)]  # every score below 0.5, yet perfectly ranked
    assert recall_score(y, scores > 0.5) == 0 and roc_auc_score(y, scores) == 1


def test_q5():
    assert math.isclose((0.8 - 0.6) / 0.4, 0.5) and math.isclose(0.2 + 0.8 * 0.5, 0.6)


class ListBlocks(torch.nn.Module):
    def __init__(self, wrap):
        super().__init__()
        layers = [torch.nn.Linear(512, 512) for _ in range(4)]
        self.blocks = torch.nn.ModuleList(layers) if wrap else layers
        self.head = torch.nn.Linear(512, 10)


def test_q6():
    assert 4 * (512 * 512 + 512) + 512 * 10 + 10 == 1_055_754
    assert sum(p.numel() for p in ListBlocks(False).parameters()) == 5130
    assert sum(p.numel() for p in ListBlocks(True).parameters()) == 1_055_754
    assert set(ListBlocks(False).state_dict()) == {"head.weight", "head.bias"}


def test_q7():
    x, y = blobs(n=3000)
    xtr, ytr, xva, yva = x[:2000], y[:2000], x[2000:], y[2000:]
    shifted = torch.roll(ytr, 1)
    model = mlp()
    hist = fit(model, xtr, shifted, 2000)
    assert round(hist[-1], 3) == 0.014 and accuracy(model, xtr, shifted) == 1.0
    assert round(100 * accuracy(model, xva, yva), 1) == 8.3
    torch.manual_seed(0)
    linear = torch.nn.Linear(20, 10, dtype=D64)
    fit(linear, xtr, shifted, 2000, lr=1e-2)
    assert round(accuracy(linear, xtr, shifted), 2) == 0.15 and round(torch.bincount(shifted).max().item() / 2000, 2) == 0.11


def onehot(t):
    return torch.nn.functional.one_hot(t, 10).double()


def test_q8():
    x, y = blobs(sep=0.5)
    xtr, ytr, xva, yva = x[:1500], y[:1500], x[1500:], y[1500:]
    leaky = mlp(d=30)
    hist = fit(leaky, torch.cat([xtr, onehot(ytr)], 1), ytr, 300)
    clean = mlp(d=20)
    hist_clean = fit(clean, xtr, ytr, 300)
    assert next(i + 1 for i, v in enumerate(hist) if v < 0.1) == 153 and min(hist_clean) > 0.1
    assert round(hist_clean[-1], 2) == 0.36
    assert round(accuracy(leaky, torch.cat([xva, onehot(yva)], 1), yva), 3) == 0.992
    assert round(accuracy(leaky, torch.cat([xva, torch.zeros(500, 10, dtype=D64)], 1), yva), 3) == 0.662
    wrong = (yva + 1) % 10
    assert round(accuracy(leaky, torch.cat([xva, onehot(wrong)], 1), wrong), 3) == 0.532
    assert round(accuracy(clean, xva, yva), 3) == 0.660


def test_q9():
    rng = np.random.default_rng(0)
    h, w, seen = 50, 0.0, {}
    cross = next(t for t in range(1, 1001) if 0.05 * t / 1000 > 2 / h)
    for t in range(1, 1001):
        w = w - 0.05 * t / 1000 * (h * w + rng.standard_normal())
        seen[t] = abs(w)
    assert cross == 801 and round(seen[800], 2) == 0.17 and round(seen[850], 1) == 1.4
    assert 7000 < seen[900] < 8000 and round(seen[950] / 1e9) == 6
    assert round(abs(1 - 0.05 * h), 1) == 1.5 and math.isclose(0.8 * 2 / h, 0.032)


def test_q10():
    assert 50_000 // 128 == 390 and 50_000 - 390 * 128 == 80 and 80 / 128 == 0.625
    assert math.ceil(50_000 / 256) == 196 and 50_000 - 195 * 256 == 80 and 80 / 256 == 0.3125


def test_q11():
    bad, n, b = 19_680, 50_000, 64
    assert math.ceil(n / b) == 782 and n - 781 * b == 16 and bad // b == 307
    steps, batches = {}, {}
    for seed in (0, 1):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        steps[seed] = (perm == bad).nonzero().item() // b
        batches[seed] = set(perm[steps[seed] * b : (steps[seed] + 1) * b].tolist())
    plain = set(range(307 * b, 308 * b))
    assert steps == {0: 524, 1: 269} and min(plain) == 19_648 and max(plain) == 19_711
    assert batches[0] & plain == {bad} and batches[1] & plain == {bad}
    assert round(100 * (1 - (1 - 64 / n) ** 63)) == 8


def test_q12():
    x = torch.zeros(3, dtype=D64, requires_grad=True)
    out = x / torch.sqrt((x**2).sum())
    out.sum().backward()
    assert torch.isnan(out).all() and torch.isnan(x.grad).all()
    x = torch.zeros(3, dtype=D64, requires_grad=True)
    torch.sqrt((x**2).sum()).backward()
    assert torch.isnan(x.grad).all()
    x = torch.zeros(3, dtype=D64, requires_grad=True)
    x.norm().backward()
    assert torch.equal(x.grad, torch.zeros(3, dtype=D64))
    x = torch.zeros(3, dtype=D64, requires_grad=True)
    out = torch.nn.functional.normalize(x, dim=0)
    out.sum().backward()
    assert torch.equal(out, torch.zeros(3, dtype=D64)) and torch.allclose(x.grad, torch.full((3,), 1e12, dtype=D64))


def test_q13():
    g = torch.Generator().manual_seed(0)
    grads = torch.randn(1_000_000, generator=g, dtype=D64) * 1e-7
    h = grads.to(torch.float16)
    tiny = torch.finfo(torch.float16).tiny
    assert round(100 * (h == 0).double().mean().item(), 1) == 23.5
    assert round(100 * ((h != 0) & (h.abs() < tiny)).double().mean().item(), 1) == 76.5
    assert tiny == 2**-14 and torch.tensor(2**-24, dtype=torch.float16).item() > 0
    assert torch.tensor(2**-26, dtype=torch.float16).item() == 0
    assert round(100 * (1 - 2 * stats.norm.sf(2**-25 / 1e-7)), 1) == 23.4
    assert round(1e6 * (2 * stats.norm.cdf(2**-25 / (1e-7 * 2**16)) - 1), 1) == 3.6
    assert ((grads * 2**16).to(torch.float16) == 0).sum() == 1
    scaled = (grads * 2**16).to(torch.float16)
    assert (scaled == 0).sum().item() == 1
    rel = ((scaled.double() / 2**16 - grads).abs() / grads.abs()).median().item()
    assert f"{rel:.1e}" == "1.7e-04" and torch.isinf(torch.tensor(65_536.0).to(torch.float16))


def test_q14():
    p = torch.zeros(1, 10, dtype=D64)
    p[0, 0] = 1.0
    assert round(CE(p, torch.tensor([0])).item(), 3) == 1.461
    assert round(torch.softmax(p, 1).max().item(), 3) == 0.232 and round(math.log(1 + math.exp(-1)), 3) == 0.313


def test_q15():
    assert math.isclose(integrate.quad(lambda t: t * t * stats.norm.pdf(t), -np.inf, 0)[0], 0.5, rel_tol=1e-9)
    shifted = integrate.quad(lambda t: t * t * stats.norm.pdf(t - 1), -np.inf, 0)[0]
    assert round(shifted, 2) == 0.08
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4000, 5, generator=g, dtype=D64)
    y = x @ torch.tensor([1.0, -1, 0.5, 0, 0], dtype=D64)
    y = (y - y.mean()) / y.std()
    losses = {}
    for relu_out in (True, False):
        torch.manual_seed(0)
        layers = [torch.nn.Linear(5, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)] + ([torch.nn.ReLU()] if relu_out else [])
        model = torch.nn.Sequential(*layers).double()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(1500):
            loss = ((model(x).squeeze(1) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        losses[relu_out] = loss.item()
    assert round(losses[True], 3) == 0.501 == round((y.clamp(max=0) ** 2).mean().item(), 3)
    assert f"{losses[False]:.1e}" == "3.6e-06"


def test_q16():
    x, y = blobs(n=3000, k=5, sep=0.3)
    xtr, ytr, xva, yva = x[:2000], y[:2000], x[2000:], y[2000:]
    out = {}
    for shuffle in (False, True):
        torch.manual_seed(0)
        model = torch.nn.Linear(20, 5, dtype=D64)
        opt = torch.optim.SGD(model.parameters(), lr=0.5)
        for epoch in range(3):
            order = torch.randperm(2000, generator=torch.Generator().manual_seed(epoch)) if shuffle else torch.argsort(ytr, stable=True)
            for start in range(0, 2000, 32):
                i = order[start : start + 32]
                loss = CE(model(xtr[i]), ytr[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred = model(xva).argmax(1)
        out[shuffle] = ((pred == yva).double().mean().item(), (pred == 4).double().mean().item())
    assert [round(v, 3) for v in out[False]] == [0.443, 0.563] and [round(v, 3) for v in out[True]] == [0.648, 0.203]
    assert round((yva == 4).double().mean().item(), 2) == 0.20 and 380 < (ytr == 4).sum().item() < 420


def test_q17():
    names = ["dog", "cat", "fox"]
    first_seen = {c: i for i, c in enumerate(names)}
    alphabetical = {c: i for i, c in enumerate(sorted(names))}
    truth = np.repeat(names, 100)
    predicted = np.array([first_seen[c] for c in truth])
    scored = np.array([alphabetical[c] for c in truth])
    assert (predicted == scored).mean() == 1 / 3
    rotated = {"dog": 1, "cat": 2, "fox": 0}
    assert (predicted == np.array([rotated[c] for c in truth])).mean() == 0


def test_q18():
    assert round(math.sqrt(1500 * 0.25)) == 19 and round(100 * math.sqrt(1500 * 0.25) / 10_000, 2) == 0.19
    rng = np.random.default_rng(0)
    accs = [(8500 + rng.binomial(1500, 0.5)) / 10_000 for _ in range(3)]
    assert [round(100 * a, 2) for a in accs] == [92.75, 92.52, 92.55] and round(100 * (max(accs) - min(accs)), 2) == 0.23
    assert round((0.005 * 10_000) ** 2 / 0.25) == 10_000


def test_q19():
    assert 4 / 1 == 4 and math.isclose(0.9 + 0.1 * 4, 1.3) and round(100 * 0.4 / 1.3, 1) == 30.8 and round(100 * 0.5 / 1.4) == 36


def test_q20():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4000, 64, generator=g, dtype=D64)
    w_true = torch.randn(64, generator=g, dtype=D64)
    y = ((x - 0.5) @ w_true + 0.3 * torch.randn(4000, generator=g, dtype=D64) > 0).double()
    model = torch.nn.Linear(64, 1).double()
    opt = torch.optim.LBFGS(model.parameters(), max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), y) + 1e-3 * (model.weight**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    xt = torch.rand(2000, 64, generator=g, dtype=D64)
    yt = ((xt - 0.5) @ w_true > 0).double()
    with torch.no_grad():
        p, p255 = torch.sigmoid(model(xt).squeeze(1)), torch.sigmoid(model(xt * 255).squeeze(1))
    assert round(100 * ((p > 0.5).double() == yt).double().mean().item(), 1) == 97.7
    assert round(100 * ((p255 > 0.5).double() == yt).double().mean().item(), 1) == 49.7
    assert round(100 * (p255 > 0.5).double().mean().item(), 2) == 0.15 and round(yt.mean().item(), 2) == 0.50
    assert round(100 * ((p255 > 0.999) | (p255 < 0.001)).double().mean().item(), 2) == 99.95


def test_q21():
    def precision(prev, fpr=0.05):
        return 0.9 * prev / (0.9 * prev + fpr * (1 - prev))

    assert round(precision(0.5), 3) == 0.947 and round(precision(0.01), 3) == 0.154
    fpr = 0.9 * 0.01 / 0.99
    assert round(fpr, 4) == 0.0091 and round(0.05 / fpr, 1) == 5.5 and math.isclose(precision(0.01, fpr), 0.5)
    positives, negatives = 1000, 99_000
    assert 0.9 * positives + 0.05 * negatives == 5850 and math.isclose(0.05 * negatives, 4950)
    assert math.isclose(0.9 * positives + fpr * negatives, 1800) and math.isclose(fpr * negatives, 900)
    assert round(precision(0.001), 3) == 0.018 and math.isclose(0.05 * 0.999, 0.04995)


def test_q22():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(4096 * 1024, generator=g, dtype=D64) * 0.02
    w[0] = 2.0
    step = w.abs().max() / 127
    q = torch.round(w / step).clamp(-127, 127)
    assert round(step.item(), 4) == 0.0157 and round(100 * (q == 0).double().mean().item(), 1) == 30.6
    assert round(100 * ((q * step - w).norm() / w.norm()).item(), 1) == 22.7
    assert round(2 * stats.norm.cdf(0.5 * step.item() / 0.02) - 1, 3) == 0.306
    from scipy import optimize

    top = optimize.brentq(lambda x: (1 - 2 * stats.norm.sf(x)) ** (4096 * 1024) - 0.5, 3, 8)
    assert round(top, 1) == 5.2 and round(top * 0.02 / 127 * 1e4) == 8
    rows = w.view(4096, 1024)
    scale = rows.abs().amax(1, keepdim=True) / 127
    qr = torch.round(rows / scale)
    assert round(100 * (qr == 0).double().mean().item(), 1) == 1.1
    assert round(100 * ((qr * scale - rows).norm() / rows.norm()).item(), 2) == 0.86
    assert round(4.5 * 0.02 / 127, 4) == 0.0007


def test_q23():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(10_000, 1000, generator=g, dtype=D64) * 3
    flips = (logits.float().argmax(1) != logits.to(torch.bfloat16).argmax(1)).double().mean().item()
    top2 = logits.topk(2, dim=1).values
    close = ((top2[:, 0] - top2[:, 1]) < 2**-4).double().mean().item()
    assert round(100 * flips, 2) == 1.65 and round(top2[:, 0].median().item(), 1) == 9.6
    assert round(100 * close, 1) == 6.3 and round(flips / close, 2) == 0.26
    assert torch.finfo(torch.bfloat16).eps == 2**-7 and round(2**-7, 4) == 0.0078


def test_q24():
    g = torch.Generator().manual_seed(1)
    w = torch.zeros(1000, dtype=D64, requires_grad=True)
    opt = torch.optim.Adam([w], lr=1e-3)

    def grad():
        return 0.01 + 0.1 * torch.randn(1000, generator=g, dtype=D64)

    for _ in range(2000):
        w.grad = grad()
        opt.step()
    before = w.detach().clone()
    w.grad = grad()
    opt.step()
    steady = (w.detach() - before).abs().mean().item()
    fresh = torch.optim.Adam([w], lr=1e-3)
    before = w.detach().clone()
    w.grad = grad()
    fresh.step()
    jump = (w.detach() - before).abs()
    assert f"{steady:.2e}" == "1.95e-04" and f"{jump.mean().item():.2e}" == "1.00e-03"
    assert round(jump.mean().item() / steady, 1) == 5.1 and round(math.sqrt(0.01**2 + 0.1**2), 2) == 0.1
    tiny = torch.zeros(3, dtype=D64, requires_grad=True)
    tiny_opt = torch.optim.Adam([tiny], lr=1e-3)
    tiny.grad = torch.full((3,), 1e-6, dtype=D64)
    tiny_opt.step()
    assert tiny_opt.defaults["eps"] == 1e-8 and torch.allclose(tiny.detach().abs(), torch.full((3,), 1e-3 * 1e-6 / (1e-6 + 1e-8), dtype=D64))
    assert round(1000 * tiny.detach().abs().max().item(), 2) == 0.99


def test_q25():
    g = np.random.default_rng(0)
    n = 200_000
    yesterday = g.standard_normal(n)
    today = 0.9 * yesterday + math.sqrt(1 - 0.81) * g.standard_normal(n)
    label = today + 0.3 * g.standard_normal(n) > 0
    fresh, stale = ((today > 0) == label).mean(), ((yesterday > 0) == label).mean()
    assert round(100 * fresh, 1) == 90.8 and round(100 * stale, 1) == 83.2 and round(np.corrcoef(today, yesterday)[0, 1], 2) == 0.9


def test_q26():
    first = (900 * -math.log(0.99) + 100 * -math.log(0.001)) / 1000
    second = (920 * -math.log(0.995) + 80 * -math.log(1e-5)) / 1000
    assert round(first, 2) == 0.70 and round(second, 2) == 0.93
    assert round(-math.log(0.99), 3) == 0.010 and round(-math.log(0.001), 2) == 6.91 and round(-math.log(1e-5), 1) == 11.5
    assert round((920 * 0.005 + 80 * 6.91) / 1000, 2) == 0.56


def test_q27():
    g = torch.Generator().manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(1000, dtype=D64))
    p.grad = torch.randn(1000, generator=g, dtype=D64) * 50 / math.sqrt(1000)
    before = torch.nn.utils.clip_grad_norm_([p], 1.0).item()
    assert 40 < before < 60 and math.isclose(p.grad.norm().item(), 1.0, rel_tol=1e-6)
    assert math.isclose(0.1 * p.grad.norm().item(), 0.1, rel_tol=1e-6) and round(50 / 4096, 3) == 0.012
    x = torch.randn(4096, 8, generator=g, dtype=D64)
    w = torch.zeros(8, dtype=D64, requires_grad=True)
    target = torch.randn(4096, generator=g, dtype=D64)
    g_sum = torch.autograd.grad(((x @ w - target) ** 2).sum(), w)[0]
    g_mean = torch.autograd.grad(((x @ w - target) ** 2).mean(), w)[0]
    assert torch.allclose(g_sum, 4096 * g_mean)


def test_q28():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5000, 20, generator=g, dtype=D64)
    w_true = torch.randn(20, generator=g, dtype=D64)
    y = (x @ w_true + 0.5 * torch.randn(5000, generator=g, dtype=D64) > 0).double()
    flip = torch.rand(5000, generator=g, dtype=D64) < 0.05
    noisy = torch.where(flip, 1 - y, y)
    model = torch.nn.Linear(20, 1).double()
    opt = torch.optim.LBFGS(model.parameters(), max_iter=300)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), noisy)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        per_row = torch.nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1), noisy, reduction="none")
    k = int(flip.sum())
    precision = flip[per_row.topk(k).indices].double().mean().item()
    recall = flip[per_row.topk(2 * k).indices].double().sum().item() / k
    assert k == 249 and round(100 * precision) == 90 and round(100 * recall, 1) == 96.8


def test_q29():
    w, total, ws = 1.0, 0.0, []
    for _ in range(400):
        total += w
        w -= 0.01 * total
        ws.append(w)
    ws = np.array(ws)
    crossings = np.where(np.diff(np.sign(ws)) != 0)[0]
    assert set(np.diff(crossings[:7]).tolist()) == {31, 32} and round(np.abs(ws[200:]).max(), 3) == 1.001
    theta = math.acos(1 - 0.01 / 2)
    assert round(2 * math.pi / theta, 1) == 62.8 and round(2 * math.pi / math.acos(0.98), 1) == 31.4
    roots = np.roots([1, -(2 - 0.01), 1])
    assert np.allclose(np.abs(roots), 1)


def test_q30():
    rng = np.random.default_rng(0)
    vocab, tails, cycles = 1000, [], []
    for _ in range(20_000):
        nxt = rng.integers(0, vocab, vocab)
        seen, tok, t = {}, int(rng.integers(vocab)), 0
        while tok not in seen:
            seen[tok] = t
            tok = int(nxt[tok])
            t += 1
        cycles.append(t - seen[tok])
        tails.append(seen[tok])
    rho = np.mean(tails) + np.mean(cycles)
    assert round(rho, 1) == 39.0 and round(np.mean(tails), 1) == 19.1 and round(np.mean(cycles), 1) == 19.9
    assert round(math.sqrt(math.pi * vocab / 2), 1) == 39.6 and round(math.sqrt(math.pi * vocab / 8), 1) == 19.8
    assert round(math.sqrt(math.pi * 50_000 / 2)) == 280
