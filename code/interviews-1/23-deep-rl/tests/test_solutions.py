"""Every number printed in the answers to Book 20, chapter 23 (Deep Reinforcement Learning): targets, gradients and
ratio statistics by hand, the two-state divergence with and without a target copy, and seeded runs of the advantage
sweep, PPO on a bandit, fitted Q iteration offline, the missing discount factor, traces and the optimal baseline."""

import itertools
import math

import numpy as np
import torch
from scipy import integrate, stats

NONNUMERIC = {}
D64 = torch.float64


def normal_moment(f):
    return integrate.quad(lambda x: f(x) * stats.norm.pdf(x), -12, 12)[0]


def test_q1():
    obs = 84 * 84 * 4
    assert obs == 28_224 and round(2 * obs * 1e6 / 1e9, 1) == 56.4 and round(84 * 84 * 1e6 / 1e9, 2) == 7.06
    assert round(2 * obs * 4 * 1e6 / 1e9) == 226 and 2 * obs / (84 * 84) == 8


def test_q2():
    draws = 1_000_000 / 4 * 32
    assert draws / 1_000_000 == 8 and f"{math.exp(-8):.1e}" == "3.4e-04"
    assert math.isclose(stats.binom.pmf(0, int(draws), 1e-6), math.exp(-8), rel_tol=1e-4)


def test_q3():
    online, target = np.array([1.0, 2.0, 1.5]), np.array([1.2, 0.8, 1.9])
    assert round(0.5 + 0.99 * target.max(), 3) == 2.381 and round(0.5 + 0.99 * target[online.argmax()], 3) == 1.292
    assert round(0.5 + 0.99 * online[online.argmax()], 2) == 2.48


def softmax_grad(logits, action, ret):
    theta = torch.tensor(logits, dtype=D64, requires_grad=True)
    (ret * torch.log_softmax(theta, 0)[action]).backward()
    return torch.softmax(theta, 0).detach().numpy(), theta.grad.numpy()


def test_q4():
    p, g = softmax_grad([1.0, 0, -1], 0, 2.0)
    assert [round(v, 3) for v in p] == [0.665, 0.245, 0.090] and round(np.exp([1.0, 0, -1]).sum(), 3) == 4.086
    assert [round(v, 3) for v in g] == [0.670, -0.489, -0.180] and abs(g.sum()) < 1e-12
    assert [round(v, 3) for v in softmax_grad([1.0, 0, -1], 2, 2.0)[1]] == [-1.330, -0.489, 1.820]


def gaussian(mu, a, sigma=0.2):
    m = torch.tensor(mu, dtype=D64, requires_grad=True)
    log_s = torch.tensor(math.log(sigma), dtype=D64, requires_grad=True)
    lp = torch.distributions.Normal(m, log_s.exp()).log_prob(torch.tensor(a, dtype=D64))
    lp.backward()
    return lp.item(), m.grad.item(), log_s.grad.item()


def test_q5():
    lp, gm, gs = gaussian(0.5, 0.9)
    assert round(lp, 3) == -1.310 and round(gm, 6) == 10 and round(gs, 6) == 3
    assert round(-math.log(0.2 * math.sqrt(2 * math.pi)), 3) == 0.690 and round(0.2 * math.sqrt(2 * math.pi), 3) == 0.501
    lp, gm, gs = gaussian(0.5, 0.5)
    assert round(lp, 3) == 0.690 and gm == 0 and round(gs, 6) == -1
    assert round(0.16 / 0.2**3 - 1 / 0.2, 6) == 15 and round(0.2 * 15, 6) == 3


def gae(rewards, values, gamma=0.99, lam=0.95):
    deltas = [r + gamma * values[t + 1] - values[t] for t, r in enumerate(rewards)]
    adv, acc = [0.0] * len(rewards), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = deltas[t] + gamma * lam * acc
        adv[t] = acc
    return deltas, adv


def test_q6():
    deltas, adv = gae([1, 0, 1], [0.5, 0.4, 0.8, 0.0])
    assert [round(d, 3) for d in deltas] == [0.896, 0.392, 0.2] and [round(a, 3) for a in adv] == [1.442, 0.580, 0.2]
    assert [round(a, 3) for a in gae([1, 0, 1], [0.5, 0.4, 0.8, 0.0], lam=1.0)[1]] == [1.480, 0.590, 0.2]
    assert round(0.99 * 0.95, 4) == 0.9405


def two_state(rounds, alpha=0.1, gamma=0.9):
    w = 1.0
    for _ in range(rounds):
        w += alpha * (gamma * 2 * w - w) * 1
    return w


def error_gradients(loss, delta=1.0):
    e = torch.tensor([10.0] + [0.1] * 31, dtype=D64, requires_grad=True)
    if loss == "square":
        (0.5 * e**2).sum().backward()
    else:
        torch.nn.functional.huber_loss(e, torch.zeros_like(e), reduction="sum", delta=delta).backward()
    return e.grad.abs()


def test_q7():
    square, huber = error_gradients("square"), error_gradients("huber")
    assert square[0] == 10 and math.isclose(square[1].item(), 0.1) and huber[0] == 1 and math.isclose(huber[1].item(), 0.1)
    assert round((square[0] / square.sum()).item(), 2) == 0.76 and round((huber[0] / huber.sum()).item(), 2) == 0.24
    assert round(square.mean().item(), 3) == 0.409 and round(huber.mean().item(), 3) == 0.128
    assert round(square.sum().item(), 1) == 13.1 and round(huber.sum().item(), 1) == 4.1
    small = error_gradients("huber", delta=0.05)
    assert torch.allclose(small, torch.full((32,), 0.05, dtype=D64)) and round((small[0] / small.sum()).item(), 3) == 0.031


def test_q8():
    second_moment = 0.5 * (100 + 1) + 0.5 * (121 + 1)
    assert second_moment == 111.5 and round(0.25 * second_moment - 0.0625, 2) == 27.81
    assert 0.25 * 1.25 - 0.0625 == 0.25 and round((0.25 * second_moment - 0.0625) / 0.25) == 111
    assert 0.25 * (0.5 * 1 + 0.5 * 2) - 0.0625 == 0.3125
    rng = np.random.default_rng(0)
    a = rng.random(1_000_000) < 0.5
    r = np.where(a, 10.0, 11.0) + rng.standard_normal(1_000_000)
    score = np.where(a, 0.5, -0.5)
    for b, var in ((0.0, 27.81), (10.5, 0.25)):
        g = (r - b) * score
        assert abs(g.mean() + 0.25) < 0.02 and math.isclose(g.var(), var, rel_tol=0.02)


def test_q9():
    assert np.mean([10 - t for t in range(10)]) == 5.5 and np.mean([100 - t for t in range(100)]) == 50.5


def test_q10():
    score = normal_moment(lambda z: (1 + z) ** 4 * z * z)
    shifted = normal_moment(lambda z: ((1 + z) ** 2 - 2) ** 2 * z * z)
    assert round(score) == 34 and round(score - 4) == 30 and round(shifted) == 22 and round(shifted - 4) == 18
    assert round(normal_moment(lambda z: 4 * (1 + z) ** 2) - 4) == 4
    assert round(normal_moment(lambda z: (1 + z) ** 2 * z * z)) == 4
    assert round(normal_moment(lambda z: ((1 + z) ** 2 - 4) ** 2 * z * z) - 4) == 14
    for est in (lambda z: (1 + z) ** 2 * z, lambda z: ((1 + z) ** 2 - 2) * z, lambda z: 2 * (1 + z)):
        assert round(normal_moment(est), 6) == 2


def test_q11():
    gl = 0.99 * 0.95
    assert round(1 / (1 - gl), 1) == 16.8 and round(gl / (1 - gl), 1) == 15.8
    assert round(gl**16, 3) == 0.375 and f"{gl**128:.1e}" == "3.9e-04"
    assert round(0.99**16, 2) == 0.85 and round(0.99**128, 2) == 0.28 and round(1 / (1 - 0.99)) == 100
    assert round(1 / (1 - 0.99 * 0.9), 1) == 9.2
    assert max(k for k in range(129) if gl**k > 0.35) == 17 and round(17 / 128, 2) == 0.13


def test_q12():
    T, c = 200, 10.0
    values = np.r_[np.full(T, c), 0.0]  # critic offsets; the terminal value is exact
    shift = gae([0.0] * T, values)[1]
    assert round(shift[0], 2) == -1.68 and round(-0.01 * c / (1 - 0.9405), 2) == -1.68
    assert round(shift[-1], 6) == -10 and round(shift[-2], 6) == -9.505
    assert round(gae([0.0] * T, values, lam=1.0)[1][0], 6) == -10
    # a shift that depends on the action (ending vs continuing) biases the score-function gradient
    p = np.array([0.5, 0.5])
    score0 = np.array([1.0, 0.0]) - p[0]  # d ln pi(a) / d logit_0
    assert round(float((p * score0 * np.array([-10.0, -1.68])).sum()), 2) == -2.08
    assert (p * score0 * -1.68).sum() == 0


def test_q13():
    r = np.array([0.7, 0.95, 1.0, 1.1, 1.25, 1.6])
    lr = np.log(r)
    assert (np.abs(r - 1) > 0.2).mean() == 0.5
    assert round((-lr).mean(), 3) == -0.063 and round(((r - 1) - lr).mean(), 3) == 0.037
    assert round(lr.mean(), 3) == 0.063 and round((0.5 * lr**2).mean(), 3) == 0.034
    x = np.linspace(0.01, 5, 1000)
    assert ((x - 1 - np.log(x)) >= 0).all()
    two = np.array([0.5, 1.6])  # ratios above 1 on average, log-ratios below 0 on average
    assert two.mean() > 1 and round(-np.log(two).mean(), 2) == 0.11


def test_q14():
    adv = np.array([2, -1, 0.5, 3.0])
    norm = (adv - adv.mean()) / adv.std()
    assert adv.mean() == 1.125 and round(adv.std(), 3) == 1.516
    assert [round(v, 3) for v in norm] == [0.577, -1.402, -0.412, 1.237]
    assert np.allclose((adv + 100 - (adv + 100).mean()) / (adv + 100).std(), norm)
    # subtracting a batch mean that includes the sample scales the expected gradient by 1 - 1/n
    reward, p, plain, centred = {0: 1.0, 1: 3.0}, 0.5, 0.0, 0.0
    for batch in itertools.product([0, 1], repeat=4):
        m = np.mean([reward[a] for a in batch])
        plain += p**4 * sum(((1 - p) if a == 0 else -p) * reward[a] for a in batch)
        centred += p**4 * sum(((1 - p) if a == 0 else -p) * (reward[a] - m) for a in batch)
    assert math.isclose(centred / plain, 0.75)


def clipped_value_loss(new, old=1.0, ret=2.0, eps=0.2):
    v = torch.tensor(new, dtype=D64, requires_grad=True)
    clipped = old + torch.clamp(v - old, -eps, eps)
    loss = torch.max((v - ret) ** 2, (clipped - ret) ** 2)
    loss.backward()
    return loss.item(), v.grad.item()


def test_q15():
    loss, grad = clipped_value_loss(1.5)
    assert round(loss, 2) == 0.64 and grad == 0 and round((1.5 - 2) ** 2, 2) == 0.25
    loss, grad = clipped_value_loss(1.1)
    assert round(loss, 2) == 0.81 and round(grad, 6) == -1.8


def test_q16():
    pr = np.array([10, 1, 1, 1.0])
    P = pr**0.6 / (pr**0.6).sum()
    w = (4 * P) ** -0.4
    assert round(10**0.6, 2) == 3.98 and round((pr**0.6).sum(), 2) == 6.98
    assert [round(v, 3) for v in P] == [0.570, 0.143, 0.143, 0.143]
    assert round(4 * P[0], 2) == 2.28 and round(w[0], 3) == 0.719 and round(w[1], 3) == 1.250
    assert [round(v, 3) for v in w / w.max()] == [0.575, 1, 1, 1]
    w1 = (4 * P) ** -1.0
    assert round((w1 / w1.max())[0], 3) == 0.251


def test_q17():
    q = torch.tensor([1.0, 2, 5], dtype=D64, requires_grad=True)
    pen = torch.logsumexp(q, 0) - q[0]
    pen.backward()
    assert round(torch.logsumexp(q, 0).item(), 3) == 5.066 and round(pen.item(), 3) == 4.066
    assert [round(v, 3) for v in q.grad.tolist()] == [-0.983, 0.047, 0.936]
    assert [round(v, 3) for v in torch.softmax(q, 0).tolist()] == [0.017, 0.047, 0.936]
    assert round((torch.logsumexp(q, 0) - q[2]).item(), 3) == 0.066


def with_target(period, steps=1000, alpha=0.1, gamma=0.9):
    w = 1.0
    for _ in range(steps // period):
        frozen = w
        for _ in range(period):
            w += alpha * (gamma * 2 * frozen - w)
    return w


def test_q18():
    for period, per_refresh in ((10, 1.52), (100, 1.80), (1000, 1.80)):
        assert round(1.8 - 0.8 * 0.9**period, 2) == per_refresh
        assert math.isclose(with_target(period, steps=period), 1.8 - 0.8 * 0.9**period)
    assert f"{with_target(10):.1e}" == "1.6e+18" and round(with_target(100)) == 357
    assert f"{1.08**1000:.1e}" == "2.7e+33" and math.isclose(two_state(1000), 1.08**1000, rel_tol=1e-9)
    assert abs(with_target(100, gamma=0.49)) < 1 and abs(two_state(1000, gamma=0.49)) < 1


def lambda_target_stats(lam, T=50, gamma=0.99):
    e = np.random.default_rng(1).normal(0, 2.0, T + 1)
    e[T] = 0.0
    w = (gamma * lam) ** np.arange(T)
    return e[0] + w @ (gamma * e[1:] - e[:-1]), math.sqrt((w**2).sum()), e


def test_q19():
    rows = {lam: lambda_target_stats(lam)[:2] for lam in (0, 0.25, 0.5, 0.75, 0.9, 1.0)}
    e = lambda_target_stats(0)[2]
    assert round(rows[0][0], 3) == 1.627 == round(0.99 * e[1], 3) and rows[0][1] == 1
    assert round(rows[0.5][0], 3) == 0.791 and round(rows[0.5][1], 3) == 1.151
    assert abs(rows[1.0][0]) < 1e-12 and round(rows[1.0][1], 3) == 5.644
    rmse = {lam: math.hypot(*v) for lam, v in rows.items()}
    assert min(rmse, key=rmse.get) == 0.5 and round(rmse[0.5], 2) == 1.40
    assert round(rmse[0], 2) == 1.91 and round(rmse[1.0], 2) == 5.64
    # averaged over critics: mean squared bias 4 g^2 (1 - lam)^2 / (1 - g^2 lam^2), finite sum
    def expected(lam, n=50, g=0.99):
        j = np.arange(1, n)
        bias2 = 4 * (g * (1 - lam) * (g * lam) ** (j - 1.0)) ** 2
        return math.sqrt(bias2.sum() + ((g * lam) ** (2 * np.arange(n))).sum())

    grid = [round(0.05 * i, 2) for i in range(21)]
    exp_rmse = {lam: expected(lam) for lam in grid}
    assert min(exp_rmse, key=exp_rmse.get) == 0.6 and round(exp_rmse[0.6], 2) == 1.59
    assert round(exp_rmse[0.0], 2) == 2.22 and round(exp_rmse[1.0], 2) == 5.64
    assert math.isclose(expected(0.5) ** 2 - 1.151**2, 4 * 0.99**2 * 0.25 / (1 - 0.99**2 * 0.25), rel_tol=1e-3)
    best = []
    r = np.random.default_rng(7)
    for _ in range(500):
        ee = np.r_[r.normal(0, 2.0, 50), 0.0]
        err = {}
        for lam in grid:
            w = (0.99 * lam) ** np.arange(50)
            err[lam] = math.hypot(ee[0] + w @ (0.99 * ee[1:] - ee[:-1]), math.sqrt((w**2).sum()))
        best.append(min(err, key=err.get))
    assert np.quantile(best, 0.05) <= 0.05 and 0.7 <= np.quantile(best, 0.95) <= 0.85
    T, gamma = 50, 0.99
    v_true = np.array([0.1 * (1 - gamma ** (T - t)) / (1 - gamma) for t in range(T + 1)])
    v_hat = v_true + e
    rewards = np.random.default_rng(0).normal(0.1, 1.0, (20_000, T))
    deltas = rewards + gamma * v_hat[1:] - v_hat[:-1]
    for lam in (0, 0.5, 1.0):
        err = v_hat[0] + deltas @ ((gamma * lam) ** np.arange(T)) - v_true[0]
        bias, sd = rows[lam]
        assert abs(err.mean() - bias) < 4 * sd / math.sqrt(20_000) and math.isclose(err.std(), sd, rel_tol=0.02)


def test_q20():
    def clip_fraction(kl):
        s = math.sqrt(2 * kl)
        m = -s * s / 2
        return stats.norm.sf((math.log(1.2) - m) / s) + stats.norm.cdf((math.log(0.8) - m) / s)

    assert round(math.sqrt(0.02), 3) == 0.141 and round(clip_fraction(0.01), 3) == 0.153
    assert round(clip_fraction(0.02), 3) == 0.311 and round(clip_fraction(0.005), 3) == 0.045
    assert round(math.log(1.2), 3) == 0.182 and round(math.log(0.8), 3) == -0.223
    s, m = math.sqrt(0.02), -0.01
    assert round(stats.norm.sf((math.log(1.2) - m) / s), 3) == 0.087 and round(stats.norm.cdf((math.log(0.8) - m) / s), 3) == 0.066
    for kl, frac in ((0.01, 0.153), (0.02, 0.311)):
        rng = np.random.default_rng(0)
        s = math.sqrt(2 * kl)
        lr = -s * s / 2 + s * rng.standard_normal(1_000_000)
        assert round((np.abs(np.exp(lr) - 1) > 0.2).mean(), 3) == frac and abs((-lr).mean() - kl) < 5e-4


def ppo_bandit(seed, clip, iters=30, n=32, epochs=10, lr=0.1, means=(0.2, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    means = np.array(means)
    logits = torch.zeros(3, dtype=D64, requires_grad=True)
    history = []
    for _ in range(iters):
        with torch.no_grad():
            p = torch.softmax(logits, 0).numpy()
            old = torch.log_softmax(logits, 0).clone()
        a = rng.choice(3, n, p=p / p.sum())
        r = means[a] + rng.standard_normal(n)
        adv = torch.tensor((r - r.mean()) / (r.std() + 1e-8))
        at = torch.tensor(a)
        opt = torch.optim.Adam([logits], lr=lr)
        for _ in range(epochs):
            ratio = torch.exp(torch.log_softmax(logits, 0)[at] - old[at])
            obj = torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv) if clip else ratio * adv
            loss = -obj.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        history.append(torch.softmax(logits, 0).detach().numpy().copy())
    return np.array(history)


def test_q21():
    runs = {clip: np.array([ppo_bandit(seed, clip) for seed in range(100)]) for clip in (False, True)}

    def stuck(h, it):
        return ((h[:, it].max(1) > 0.99) & (h[:, it].argmax(1) != 0)).mean()

    plain, clipped = runs[False], runs[True]
    assert round(plain[:, 29, 0].mean(), 3) == 0.838 and round(clipped[:, 29, 0].mean(), 3) == 0.923
    assert stuck(plain, 29) == 0.12 and stuck(clipped, 29) == 0.01 and stuck(plain, 9) == 0.10
    assert round(plain[:, 9, 0].mean(), 3) == 0.735 and round(clipped[:, 9, 0].mean(), 3) == 0.670
    assert round(plain[:, 0].max(1).mean(), 2) == 0.67 and round(clipped[:, 0].max(1).mean(), 2) == 0.40
    assert round(1 / math.sqrt(32 / 3), 2) == 0.31 and f"{(2 / 3) ** 32:.1e}" == "2.3e-06"
    # the clip is no hard bound: single runs move a probability by up to 1.7 in the first iteration
    assert round((clipped[:, 0] * 3).max(), 1) == 1.7


def fitted_q(shared, gamma=0.99, iters=3000, n_states=5, n_actions=10):
    offsets = np.random.default_rng(0).standard_normal((n_states, n_actions))
    offsets[:, 0] = 0.0
    logged = np.zeros(n_states)
    for _ in range(iters):
        if shared:
            nxt = [logged[(s + 1) % n_states] + offsets[(s + 1) % n_states].max() for s in range(n_states)]
        else:
            nxt = [max(logged[(s + 1) % n_states], offsets[(s + 1) % n_states, 1:].max()) for s in range(n_states)]
        logged = gamma * np.array(nxt)
    table = offsets.copy()
    table[:, 0] = logged
    return logged, table.argmax(1), offsets.max(1)


def test_q22():
    logged, greedy, maxima = fitted_q(False)
    assert round(logged.min(), 2) == 1.86 and round(logged.max(), 2) == 1.94
    assert (greedy != 0).sum() == 1 and round(maxima.min(), 2) == 1.04 and round(maxima.max(), 2) == 1.96
    shared, _, _ = fitted_q(True)
    offsets = np.random.default_rng(0).standard_normal((5, 10))
    offsets[:, 0] = 0.0
    assert (offsets.argmax(1) != 0).all()  # shared: Q(s, a) - Q(s, 0) is the draw, positive at the arg max
    spread = np.random.default_rng(3).standard_normal((20_000, 5, 9)).max(2).mean(1) * 99
    assert [round(v) for v in np.quantile(spread, [0.05, 0.95])] == [105, 193]
    assert round(maxima.mean(), 2) == 1.43 and all(141 < v < 143 for v in shared)
    assert round(0.99 * maxima.mean() / 0.01) == 142 and round(fitted_q(True, gamma=0.9)[0].mean(), 1) == 12.9


def test_q23():
    gamma, p, n = 0.4, 0.5, 200_000
    assert round(-1 + gamma * 2, 6) == -0.2 and -1 + 2 == 1
    rng = np.random.default_rng(0)
    a = (rng.random((n, 2)) < p).astype(float)
    score = (a - p) / (p * (1 - p))
    g0, g1 = -a[:, 0] + gamma * 2 * a[:, 1], 2 * a[:, 1]
    plain = (score[:, 0] * g0 + score[:, 1] * g1).mean()
    discounted = (score[:, 0] * g0 + gamma * score[:, 1] * g1).mean()
    assert round(plain, 3) == 1.002 and round(discounted, 3) == -0.199 and -1 + 0.5 * 2 == 0


def test_q24():
    ratios = np.array([1.8, 0.2])
    assert np.allclose(ratios, [0.9 / 0.5, 0.1 / 0.5]) and ratios.mean() == 1 and round((ratios**2).mean(), 2) == 1.64
    assert round(1.64**3 - 1, 2) == 3.41 and round(0.6**3, 3) == 0.216 and round(0.52**3 - 0.216**2, 3) == 0.094
    assert round(1.64**10 - 1) == 140 and round(1.8**10) == 357
    rng = np.random.default_rng(0)
    rho = np.where(rng.random((1_000_000, 3)) < 0.5, 1.8, 0.2)
    prod, trace = rho.prod(1), np.minimum(rho, 1).prod(1)
    assert round(prod.mean(), 3) == 0.996 and round(prod.var(), 2) == 3.39
    assert round(trace.mean(), 3) == 0.215 and round(trace.var(), 3) == 0.094


def surrogate(p, old, adv, eps=0.2):
    r = p / old
    return (old * torch.min(r * adv, torch.clamp(r, 1 - eps, 1 + eps) * adv)).sum()


def test_q25():
    old = torch.tensor([0.5, 0.3, 0.2], dtype=D64)
    adv = torch.tensor([1.0, -1, -1], dtype=D64)
    assert abs((old * adv).sum().item()) < 1e-12 and math.isclose(0.2 * (old * adv.abs()).sum().item(), 0.2)
    for p in ([0.6, 0.24, 0.16], [1.0, 0, 0], [0.7, 0.14, 0.16], [0.9, 0.05, 0.05]):
        assert math.isclose(surrogate(torch.tensor(p, dtype=D64), old, adv).item(), 0.2)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        p = torch.tensor(rng.dirichlet(np.ones(3)), dtype=D64)
        assert surrogate(p, old, adv).item() <= 0.2 + 1e-12
    tight = torch.tensor([0.6, 0.24, 0.16], dtype=D64)
    assert round((old * torch.log(old / tight)).sum().item(), 3) == 0.020
    for eps2 in (1e-3, 1e-6, 1e-9):
        far = torch.tensor([1 - 0.16 - eps2, eps2, 0.16], dtype=D64)
        assert math.isclose(surrogate(far, old, adv).item(), 0.2)
    assert (old * torch.log(old / torch.tensor([1 - 0.16 - 1e-9, 1e-9, 0.16], dtype=D64))).sum().item() > 5
    ends = {}
    for lr in (0.1, 0.01):
        logits = torch.log(old).clone().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=lr)
        for _ in range(1000):
            loss = -surrogate(torch.softmax(logits, 0), old, adv)
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = torch.softmax(logits, 0).detach()
        ends[lr] = (p, (old * torch.log(old / p)).sum().item(), surrogate(p, old, adv).item())
    p, kl, value = ends[0.1]
    assert [round(v, 3) for v in p.tolist()] == [0.888, 0.067, 0.045] and math.isclose(value, 0.2)
    assert [round(v, 2) for v in (p / old).tolist()] == [1.78, 0.22, 0.22] and round(kl, 3) == 0.461
    p, kl, value = ends[0.01]
    assert [round(v, 3) for v in p.tolist()] == [0.650, 0.210, 0.140] and round(kl, 3) == 0.047 and math.isclose(value, 0.2)
    assert round(0.461 / 0.0204) in (22, 23)
    old2 = torch.tensor([0.7, 0.2, 0.1], dtype=D64)
    adv2 = torch.tensor([1.0, -1, -1], dtype=D64)
    adv2 = adv2 - (old2 * adv2).sum()
    assert [round(v, 2) for v in adv2.tolist()] == [0.6, -1.4, -1.4]
    bound = 0.2 * (old2 * adv2.abs()).sum().item()
    closest = torch.tensor([0.84, 0.16 * 2 / 3, 0.16 / 3], dtype=D64)
    assert round(bound, 3) == 0.168 and math.isclose(surrogate(closest, old2, adv2).item(), bound)
    assert round(0.84 - 0.7, 2) == 0.14 and round(0.2 * 0.3, 2) == 0.06
    assert round((closest / old2)[1].item(), 2) == 0.53 and round((old2 * torch.log(old2 / closest)).sum().item(), 3) == 0.061
    inside = torch.tensor([0.84, 0.16, 0.08], dtype=D64)
    assert surrogate(inside / inside.sum(), old2, adv2).item() < bound
