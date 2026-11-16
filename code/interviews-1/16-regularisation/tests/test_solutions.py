"""Every number printed in the answers to Book 20, chapter 16 (Regularisation): exact values, a seeded dropout check and simulations."""

import itertools
import math

import numpy as np
import torch
from scipy import integrate, stats

NONNUMERIC = {4: "which augmentations preserve which labels: a reasoning question with no number"}


def test_q1():
    torch.manual_seed(0)
    drop = torch.nn.Dropout(0.2)
    drop.train()
    out = drop(torch.full((1_000_000,), 3.0, dtype=torch.float64))
    assert set(out.unique().tolist()) == {0.0, 3.75}
    assert abs(out.mean().item() - 3) < 0.005 and abs(out.var().item() - 2.25) < 0.01
    assert math.isclose(9 * 0.2 / 0.8, 2.25) and math.isclose(9 * 0.2 * 0.8, 1.44) and math.isclose(9 * 0.5 / 0.5, 9)


def test_q2():
    r = np.random.default_rng(0)
    a = 2.0
    kept = (r.random(1_000_000) < 0.8) * a
    assert abs(kept.mean() - 0.8 * a) < 0.005
    assert math.isclose(1 / 0.8, 1.25) and round(1.25**3, 2) == 1.95 and round(1.25**2, 2) == 1.56


def test_q3():
    assert round(-math.log(0.91), 3) == 0.094 and round(-math.log(0.991), 3) == 0.009


def test_q5():
    stop = 12_000 + 10 * 500
    assert stop == 17_000 and round(5000 / stop, 2) == 0.29 and 12_000 + 2 * 500 == 13_000


def test_q6():
    outs = []
    for m in itertools.product([0, 1], repeat=2):
        outs.append(max(0.0, 2 * (m[0] * 1 + m[1] * -1)))
    assert sorted(outs) == [0, 0, 0, 2] and np.mean(outs) == 0.5 and max(0, 1 - 1) == 0
    outs2 = [max(0.0, 2 * (m[0] + m[1])) for m in itertools.product([0, 1], repeat=2)]
    assert np.mean(outs2) == 2


def test_q7():
    drop = [0.5 * ell / 50 for ell in range(1, 51)]
    assert math.isclose(50 - sum(drop), 37.25) and math.isclose(sum(drop) / 50, 0.255)
    assert math.isclose(drop[0], 0.01) and drop[-1] == 0.5


def test_q8():
    gap = math.log(0.91 / 0.01)
    need = math.log(0.99 * 9 / 0.01)
    assert round(gap, 2) == 4.51 and round(need, 2) == 6.79 and round(gap / need, 3) == 0.664
    logits = torch.tensor([gap] + [0.0] * 9, dtype=torch.float64)
    assert math.isclose(torch.softmax(logits, 0)[0].item(), 0.91)
    assert math.isclose(torch.softmax(logits / (gap / need), 0)[0].item(), 0.99)
    assert round(gap / math.log(0.999 * 9 / 0.001), 2) == 0.50


def test_q9():
    k, rho = 8, 0.5
    assert math.isclose(rho + (1 - rho) / k, 0.5625)
    r = np.random.default_rng(0)
    shared = r.standard_normal(200_000)
    own = r.standard_normal((200_000, k))
    err = math.sqrt(rho) * shared[:, None] + math.sqrt(1 - rho) * own
    assert abs(err.mean(1).var() - 0.5625) < 0.01
    assert math.isclose(3 / 7 + (1 - 3 / 7) / 8, 0.5)


def test_q10():
    assert math.isclose(0.5 * 0.05, 0.025) and math.isclose(1 - 0.025, 0.975) and math.isclose(1 / 0.025, 40)


def test_q11():
    prec = 50_000 * 1e-4
    assert math.isclose(prec, 5) and round(1 / math.sqrt(prec), 3) == 0.447 and round(1 / math.sqrt(2 * prec), 3) == 0.316
    assert math.isclose(5 / 100_000, 5e-5)


def test_q12():
    r = np.random.default_rng(0)
    x, w, y, p = np.array([1.5, -0.5, 2.0]), np.array([0.3, 1.2, -0.4]), 0.7, 0.5
    masks = np.array(list(itertools.product([0, 1], repeat=3)))
    preds = (masks * w * x).sum(1) / (1 - p)
    exact = ((y - preds) ** 2).mean()
    assert math.isclose(exact, (y - w @ x) ** 2 + p / (1 - p) * ((w * x) ** 2).sum())
    xs = r.standard_normal((50, 3))
    pen = p / (1 - p) * (w**2 * (xs**2).sum(0)).sum()
    pen10 = p / (1 - p) * ((w / np.array([10, 1, 1])) ** 2 * ((xs * np.array([10, 1, 1])) ** 2).sum(0)).sum()
    assert math.isclose(pen, pen10)
    assert math.isclose(0.2 / 0.8, 0.25)


def test_q13():
    q = np.array([0.925, 0.025, 0.025, 0.025])
    p = np.array([0.7, 0.1, 0.1, 0.1])
    total = -(q * np.log(p)).sum()
    hard, unif = -math.log(0.7), -np.log(p).mean()
    assert math.isclose(total, 0.9 * hard + 0.1 * unif)
    assert round(hard, 3) == 0.357 and round(0.9 * hard, 3) == 0.321 and round(unif, 3) == 1.816 and round(0.1 * unif, 3) == 0.182
    assert round(total, 3) == 0.503
    ent, kl = -(q * np.log(q)).sum(), (q * np.log(q / p)).sum()
    assert math.isclose(ent + kl, total) and round(ent, 3) == 0.349 and round(kl, 3) == 0.154
    z = torch.tensor(np.log(p), requires_grad=True)
    (-(torch.log_softmax(z, 0)).mean()).backward()
    assert torch.allclose(z.grad, torch.tensor(p - 0.25))
    assert round(math.log(4), 3) == 1.386


def stops(patience, reps=4000, seed=0):
    r = np.random.default_rng(seed)
    out, regret = [], []
    true = np.concatenate([1 - 0.001 * np.arange(40), np.full(160, 1 - 0.039)])
    for _ in range(reps):
        obs = true + r.normal(0, 0.01, 200)
        best, best_i, k = np.inf, 0, 0
        for i, o in enumerate(obs):
            if o < best:
                best, best_i, k = o, i, 0
            else:
                k += 1
                if k >= patience:
                    break
        out.append(i)
        regret.append(true[best_i] - true.min())
    return np.median(out), np.mean(np.array(out) < 40), np.mean(regret)


def test_q14():
    med, early, loss = stops(5)
    assert med == 10 and round(early, 3) == 0.999 and round(loss, 3) == 0.033
    med, early, loss = stops(20)
    assert med == 66 and round(early, 2) == 0.05 and round(loss, 4) == 0.0027
    assert math.isclose(0.001 * 39, 0.039)


def test_q15():
    def floor(a):
        b = stats.beta(a, a)
        return integrate.quad(lambda lam: b.pdf(lam) * -(lam * math.log(lam) + (1 - lam) * math.log(1 - lam)), 0, 1, limit=200)[0]

    assert round(floor(0.2), 3) == 0.228 and math.isclose(floor(1.0), 0.5, rel_tol=1e-9)
    r = np.random.default_rng(0)
    lam = r.beta(0.2, 0.2, 1_000_000)
    lam = np.clip(lam, 1e-12, 1 - 1e-12)
    assert abs((-(lam * np.log(lam) + (1 - lam) * np.log(1 - lam))).mean() - 0.228) < 0.002
