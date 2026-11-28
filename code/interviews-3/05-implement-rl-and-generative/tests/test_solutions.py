"""Book 22, chapter 5 (Implement Reinforcement Learning and Generative Models): every part against an exact answer.

Oracles: linear solves and brute force over policies for the tabular methods, lab.rl_ppo, lab.rl_replay, lab.rl_games'
exact game values, lab.diffusion, lab.flowmatch and lab.vae as second routes, and lab.toy2d's exact denoisers and
velocities. The classic wrong version is written inline and must fail the same check. No test asserts a timing.
"""

import itertools
import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from lab import diffusion, flowmatch, rl_games, rl_ppo, rl_replay, toy2d, vae
from lab.rl_envs import CliffWalk, GridWorld

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import iv_cfg  # noqa: E402
import iv_cfg_sample  # noqa: E402
import iv_ddim  # noqa: E402
import iv_ddpm_loss  # noqa: E402
import iv_ddpm_sample  # noqa: E402
import iv_ddpm_step  # noqa: E402
import iv_double_dqn  # noqa: E402
import iv_dqn_target  # noqa: E402
import iv_elbo  # noqa: E402
import iv_entropy  # noqa: E402
import iv_eps_greedy  # noqa: E402
import iv_fm_loss  # noqa: E402
import iv_forward  # noqa: E402
import iv_gae_batch  # noqa: E402
import iv_gae_simple  # noqa: E402
import iv_gan_losses  # noqa: E402
import iv_mcts  # noqa: E402
import iv_nstep  # noqa: E402
import iv_ode  # noqa: E402
import iv_param  # noqa: E402
import iv_policy_eval  # noqa: E402
import iv_ppo_loss  # noqa: E402
import iv_q_update  # noqa: E402
import iv_reinforce  # noqa: E402
import iv_replay  # noqa: E402
import iv_returns  # noqa: E402
import iv_sarsa  # noqa: E402
import iv_uct  # noqa: E402
import iv_vae_kl  # noqa: E402
import iv_value_iter  # noqa: E402

NONNUMERIC = {}
torch.set_default_dtype(torch.float32)


def patched(name, old, new):
    """A copy of module `name` with one text replaced: the classic wrong version."""
    import types

    src = (Path(__file__).resolve().parents[1] / "python" / f"{name}.py").read_text()
    assert src.count(old) == 1
    mod = types.ModuleType(name + "_mutant")
    exec(compile(src.replace(old, new), name, "exec"), mod.__dict__)
    return mod


def gen(seed):
    return torch.Generator().manual_seed(seed)


def grid():
    return GridWorld(3, 4, walls=[(1, 1)], rewards={(0, 3): 1.0, (1, 3): -1.0}, slip=0.2, cost=-0.04)


def oracle(name, T=1000):
    sched = diffusion.linear_schedule(T)
    return toy2d.mixture(name), sched, toy2d.diffusion_oracle(toy2d.mixture(name), sched)


def test_q1():
    q, eps = [1.0, 3.0, 3.0, 0.0], 0.2
    assert np.allclose(iv_eps_greedy.eps_greedy_probs(q, eps), [0.05, 0.45, 0.45, 0.05])
    rng = np.random.default_rng(1)
    freq = np.bincount([iv_eps_greedy.eps_greedy(q, eps, rng) for _ in range(40000)], minlength=4) / 40000
    assert np.abs(freq - [0.05, 0.45, 0.45, 0.05]).max() < 0.01
    # wrong: np.argmax takes the first of the tied actions, so action 2 is picked only by exploration
    rng = np.random.default_rng(1)
    wrong = [int(rng.integers(4)) if rng.random() < eps else int(np.argmax(q)) for _ in range(40000)]
    f2 = np.bincount(wrong, minlength=4) / 40000
    assert abs(f2[1] - 0.85) < 0.01 and abs(f2[2] - 0.05) < 0.01


def test_q2():
    r = np.array([1.0, 0, 2, 1, 1, 0, 0, 5])
    ends = np.array([0, 0, 1, 0, 1, 0, 0, 1], bool)
    g = iv_returns.returns_to_go(r, ends, 0.9)
    want, start = [], 0
    for stop in np.flatnonzero(ends):
        ep = r[start:stop + 1]
        want += [sum(0.9 ** i * x for i, x in enumerate(ep[t:])) for t in range(len(ep))]
        start = stop + 1
    assert np.allclose(g, want)
    # wrong: no reset at episode ends, so each episode's last step inherits the next episode's return
    acc, wrong = 0.0, np.zeros(8)
    for t in range(7, -1, -1):
        acc = r[t] + 0.9 * acc
        wrong[t] = acc
    assert not np.isclose(wrong[2], g[2]) and np.isclose(wrong[7], g[7])


def test_q8():
    P, r, _ = grid().arrays()
    pi = np.random.default_rng(3).dirichlet(np.ones(4), size=len(r))
    V = iv_policy_eval.evaluate(P, r, pi, 0.95)
    assert np.allclose(V, iv_policy_eval.evaluate_iterative(P, r, pi, 0.95), atol=1e-9)
    # the Bellman equation holds at every state
    assert np.allclose(V, (pi * (r + 0.95 * P @ V)).sum(1))
    # wrong: P_pi transposed (from-state and to-state swapped) gives other values
    P_t = np.einsum("sa,sat->ts", pi, P)
    wrong = np.linalg.solve(np.eye(len(r)) - 0.95 * P_t, (pi * r).sum(1))
    assert np.abs(wrong - V).max() > 0.1


def test_q3():
    ours, lab = iv_replay.Replay(5, 2, seed=4), rl_replay.ReplayBuffer(5, (2,), (), seed=4)
    for i in range(8):
        s = np.array([i, -i], np.float32)
        ours.add(s, i % 4, float(i), s + 1, i == 7)
        lab.add(s, i % 4, float(i), s + 1, i == 7)
    assert ours.size == 5 and sorted(ours.r.tolist()) == [3, 4, 5, 6, 7]  # 0, 1, 2 overwritten
    for a, b in zip(ours.sample(64), lab.sample(64), strict=True):
        assert np.array_equal(a, b)
    # wrong: sampling over the whole capacity before the ring is full draws empty slots
    young = iv_replay.Replay(100, 2, seed=4)
    for _ in range(3):
        young.add(np.ones(2), 0, 1.0, np.ones(2), False)
    assert (young.sample(64)[2] == 1).all()
    idx = young.rng.integers(0, young.capacity, 64)
    assert (young.r[idx] == 0).mean() > 0.9


def test_q4():
    ab = iv_forward.linear_alpha_bar(1000)
    lab = diffusion.linear_schedule(1000)
    assert torch.allclose(ab, lab.alpha_bar, rtol=1e-12, atol=0)
    x0 = torch.randn(6, 2, generator=gen(5), dtype=torch.float64)
    k, noise = torch.tensor([1, 10, 100, 500, 999, 1000]), torch.randn(6, 2, generator=gen(6), dtype=torch.float64)
    assert torch.allclose(iv_forward.q_sample(ab, x0, k, noise), diffusion.q_sample(lab, x0, k, noise))
    # moments: a constant x0 = 2 at k = 500
    n = 200_000
    xk = iv_forward.q_sample(ab, torch.full((n, 1), 2.0, dtype=torch.float64), torch.full((n,), 500),
                             torch.randn(n, 1, generator=gen(7), dtype=torch.float64))
    a = float(ab[500])
    assert abs(float(xk.mean()) - 2 * math.sqrt(a)) < 0.01 and abs(float(xk.var()) - (1 - a)) < 0.01
    # wrong: alpha_k = 1 - beta_k in place of the cumulative product keeps almost all of x0
    betas = torch.linspace(1e-4, 0.02, 1000, dtype=torch.float64)
    assert float(1 - betas[499]) > 0.98 and a < 0.08


def test_q5():
    z = torch.randn(5, 7, generator=gen(6))
    assert torch.allclose(iv_entropy.entropy_from_logits(z), torch.distributions.Categorical(logits=z).entropy(),
                          atol=1e-6)
    masked = z.clone()
    masked[:, 4:] = float("-inf")
    h = iv_entropy.entropy_from_logits(masked)
    assert torch.allclose(h, torch.distributions.Categorical(logits=z[:, :4]).entropy(), atol=1e-6)
    # wrong: -(p * log p).sum() is nan where p = 0 and log p = -inf
    logp = torch.log_softmax(masked, -1)
    assert torch.isnan(-(logp.exp() * logp).sum(-1)).all()
    # gradients through a masked row: finite, equal to Categorical's, 0 on the masked actions
    zg = masked.clone().requires_grad_(True)
    iv_entropy.entropy_from_logits(zg).sum().backward()
    zc = masked.clone().requires_grad_(True)
    torch.distributions.Categorical(logits=zc).entropy().sum().backward()
    assert torch.isfinite(zg.grad).all() and (zg.grad[:, 4:] == 0).all()
    assert torch.allclose(zg.grad, zc.grad, atol=1e-6)
    # wrong: a single where around p * log p; its unselected branch is still differentiated, 0 * -inf = nan
    one = patched("iv_entropy", "-(p * torch.where(p > 0, logp, torch.zeros_like(logp))).sum(-1)",
                  "-torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(-1)")
    zw = masked.clone().requires_grad_(True)
    one.entropy_from_logits(zw).sum().backward()
    assert torch.isnan(zw.grad).all()
    # uniform logits give log K
    assert torch.allclose(iv_entropy.entropy_from_logits(torch.zeros(1, 7)), torch.tensor([math.log(7)]))


def test_q6():
    real, fake = torch.randn(64, generator=gen(7)), torch.randn(64, generator=gen(8))
    bce = F.binary_cross_entropy_with_logits
    want_d = bce(real, torch.ones(64)) + bce(fake, torch.zeros(64))
    assert torch.allclose(iv_gan_losses.d_loss(real, fake), want_d)
    assert torch.allclose(iv_gan_losses.g_loss(fake), bce(fake, torch.ones(64)))
    assert torch.allclose(iv_gan_losses.g_loss_saturating(fake), -bce(fake, torch.zeros(64)))
    # at the start, D rejects the fakes: logit -6. The gradient of each generator loss in that logit:
    lg = torch.tensor([-6.0], requires_grad=True)
    (g_ns,) = torch.autograd.grad(iv_gan_losses.g_loss(lg), lg)
    (g_sat,) = torch.autograd.grad(iv_gan_losses.g_loss_saturating(lg), lg)
    assert abs(float(g_ns) + torch.sigmoid(torch.tensor(6.0))) < 1e-6
    assert abs(float(g_sat) + torch.sigmoid(torch.tensor(-6.0))) < 1e-6
    assert 400 < float(g_ns / g_sat) < 405  # e^6 = 403


def test_q7():
    mean, logvar = torch.randn(4, 3, generator=gen(8), dtype=torch.float64), \
        torch.randn(4, 3, generator=gen(9), dtype=torch.float64)
    kl = iv_vae_kl.gaussian_kl(mean, logvar)
    assert torch.allclose(kl, vae.gaussian_kl(mean, logvar).sum(1))
    # Monte Carlo: E_q[log q(z) - log p(z)] with z drawn by the reparameterisation
    m, lv = mean[:1].expand(400_000, 3), logvar[:1].expand(400_000, 3)
    z = iv_vae_kl.reparameterise(m, lv, gen(10))
    q = torch.distributions.Normal(m, (0.5 * lv).exp())
    mc = (q.log_prob(z) - torch.distributions.Normal(0.0, 1.0).log_prob(z)).sum(1).mean()
    assert abs(float(mc - kl[0])) < 0.02
    # wrong: exp(logvar) used as the standard deviation draws z with the wrong spread
    z_bad = m + lv.exp() * torch.randn(m.shape, generator=gen(10), dtype=m.dtype)
    assert abs(float(z_bad.var(0).log()[0] - logvar[0, 0])) > 0.3 or abs(float(logvar[0, 0])) < 0.3
    # gradients reach both parameters through the sample
    mu, lvar = torch.zeros(1, 2, requires_grad=True), torch.zeros(1, 2, requires_grad=True)
    (iv_vae_kl.reparameterise(mu, lvar, gen(11)) ** 2).sum().backward()
    assert mu.grad.abs().sum() > 0 and lvar.grad.abs().sum() > 0


def test_q9():
    env = GridWorld(2, 3, rewards={(0, 2): 1.0, (1, 2): -1.0}, slip=0.1, cost=-0.04)
    P, r, _ = env.arrays()
    V, pi = iv_value_iter.value_iteration(P, r, 0.9)
    S = len(r)
    best = np.full(S, -np.inf)
    for actions in itertools.product(range(4), repeat=S):  # all 4^6 deterministic policies
        P_pi, r_pi = P[np.arange(S), actions], r[np.arange(S), actions]
        best = np.maximum(best, np.linalg.solve(np.eye(S) - 0.9 * P_pi, r_pi))
    assert np.abs(V - best).max() < 1e-9
    P_pi, r_pi = P[np.arange(S), pi], r[np.arange(S), pi]
    assert np.allclose(np.linalg.solve(np.eye(S) - 0.9 * P_pi, r_pi), best, atol=1e-9)


def corridor():
    return GridWorld(1, 6, rewards={(0, 5): 1.0}, limit=7)


def test_q10():
    P, r, _ = corridor().arrays()
    V = np.zeros(6)
    for _ in range(500):
        V = (r + 0.9 * P @ V).max(1)
    Q_star = r + 0.9 * P @ V
    right = iv_q_update.q_learning(corridor(), 6, 3000, 0.1, 0.9, 0.5, seed=10)
    cut = iv_q_update.q_learning(corridor(), 6, 3000, 0.1, 0.9, 0.5, seed=10, cut_bootstrap=True)
    err = np.abs(right[:5] - Q_star[:5]).max()
    err_cut = np.abs(cut[:5].max(1) - Q_star[:5].max(1)).max()
    assert err < 0.01 and err_cut > 0.1, (err, err_cut)
    assert abs(Q_star[0].max() - 0.9 ** 4) < 1e-12 and abs(cut[0].max() - 0.451) < 0.005


def greedy_path(env, Q):
    s, n = env.start, 0
    while n < 100:
        s, _, done = env.land(s, int(Q[s].argmax()))
        n += 1
        if done:
            return n
    return n


def test_q11():
    paths = {}
    for method in ("sarsa", "q"):
        Q = iv_sarsa.td_control(CliffWalk(), 500, 0.5, 1.0, 0.1, seed=11, method=method)
        paths[method] = greedy_path(CliffWalk(), Q)
    assert paths["q"] == 13 and paths["sarsa"] == 17, paths  # the edge of the cliff, and two rows up


def test_q12():
    logits, r = torch.zeros(4, dtype=torch.float64), torch.tensor([1.0, 2.0, 3.0, 10.0], dtype=torch.float64)
    exact = iv_reinforce.exact_grad(logits, r)
    assert torch.allclose(exact, torch.tensor([-0.75, -0.5, -0.25, 1.5], dtype=torch.float64))
    big = iv_reinforce.reinforce_grad(logits, r, 200_000, gen(12), baseline=0.0)
    assert (big - exact).abs().max() < 0.03
    est = {b: torch.stack([iv_reinforce.reinforce_grad(logits, r, 32, gen(100 + i), baseline=b)
                           for i in range(400)]) for b in (0.0, 4.0)}
    for b in est:
        assert (est[b].mean(0) - exact).abs().max() < 0.12  # both unbiased
    ratio = float(est[0.0].var(0).sum() / est[4.0].var(0).sum())
    assert 2.8 < ratio < 3.1, ratio  # the baseline cuts the variance about three times


def test_q13():
    rng = np.random.default_rng(13)
    r, v = rng.normal(size=8), rng.normal(size=8)
    term = np.array([0, 0, 1, 0, 0, 0, 1, 0], bool)
    adv, ret = iv_gae_simple.gae(r, v, 0.7, term, 0.99, 0.95)
    nxt = torch.tensor(np.append(v[1:], 0.7))[:, None]
    tt = torch.tensor(term)[:, None]
    la, lr = rl_ppo.gae(torch.tensor(r)[:, None], torch.tensor(v)[:, None], nxt, tt, tt, 0.99, 0.95)
    assert np.allclose(adv, la[:, 0]) and np.allclose(ret, lr[:, 0])
    a0, _ = iv_gae_simple.gae(r, v, 0.7, term, 0.99, 0.0)
    assert np.allclose(a0, r + 0.99 * (1 - term) * np.append(v[1:], 0.7) - v)  # lambda 0: TD errors
    a1, _ = iv_gae_simple.gae(r, v, 0.7, term, 0.99, 1.0)
    g = sum(0.99 ** i * x for i, x in enumerate(r[3:7]))
    assert np.isclose(a1[3], g - v[3])  # lambda 1: the return minus the value, inside an episode


def test_q14():
    g = gen(14)
    T, A = 6, 3
    logits = torch.randn(2, T, A, generator=g)
    actions = torch.randint(0, A, (2, T), generator=g)
    logp_old = torch.log_softmax(logits + 0.3 * torch.randn(2, T, A, generator=g), -1).gather(
        -1, actions[..., None])[..., 0]
    adv, ret, val = (torch.randn(2, T, generator=g) for _ in range(3))
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    loss = iv_ppo_loss.ppo_loss(logits, actions, logp_old, adv, ret, val, mask, entropy_coef=0.0, value_coef=0.0)
    logp = torch.log_softmax(logits, -1).gather(-1, actions[..., None])[..., 0]
    lab, _, _ = rl_ppo.clipped_policy_loss(logp, logp_old, adv, 0.2, mask)
    assert torch.allclose(loss, lab)
    full = iv_ppo_loss.ppo_loss(logits, actions, logp_old, adv, ret, val, mask)
    # garbage after the end of an episode changes nothing
    adv2, val2 = adv.clone(), val.clone()
    adv2[1, 3:], val2[1, 3:] = 100.0, -100.0
    assert torch.allclose(full, iv_ppo_loss.ppo_loss(logits, actions, logp_old, adv2, ret, val2, mask))
    # wrong: zeroing the padded terms and dividing by every position shrinks the loss by 9/12
    m = mask.float()
    ratio = torch.exp(logp - logp_old)
    surr = torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    assert not torch.allclose(-(surr * m).mean(), lab)


def nets(seed):
    torch.manual_seed(seed)
    online = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    target = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    return online, target


def test_q15():
    online, target = nets(15)
    g = gen(15)
    s, s2 = torch.randn(8, 3, generator=g), torch.randn(8, 3, generator=g)
    a, r = torch.randint(0, 4, (8,), generator=g), torch.randn(8, generator=g)
    term = torch.tensor([0, 0, 1, 0, 0, 1, 0, 0], dtype=torch.float32)
    y = iv_dqn_target.dqn_targets(target, r, s2, term, 0.99)
    for i in range(8):
        want = r[i] + (0 if term[i] else 0.99 * target(s2[i:i + 1]).max())
        assert torch.allclose(y[i], want)
    before = [p.detach().clone() for p in target.parameters()]
    iv_dqn_target.dqn_loss(online, target, s, a, r, s2, term, 0.99).backward()
    assert all(p.grad is None for p in target.parameters()) and all(p.grad is not None for p in online.parameters())
    assert all(torch.equal(p, b) for p, b in zip(target.parameters(), before, strict=True))
    iv_dqn_target.polyak(target, online, 0.1)
    for p, b, o in zip(target.parameters(), before, online.parameters(), strict=True):
        assert torch.allclose(p, 0.9 * b + 0.1 * o)
    iv_dqn_target.polyak(target, online, 1.0)
    assert all(torch.allclose(p, o) for p, o in zip(target.parameters(), online.parameters(), strict=True))


def test_q16():
    q_online = torch.tensor([[1.0, 5.0, 2.0]])
    q_target = torch.tensor([[4.0, 0.5, 3.0]])
    y = iv_double_dqn.double_dqn_targets(lambda s: q_online, lambda s: q_target, torch.zeros(1), None,
                                         torch.zeros(1), 1.0)
    assert float(y) == 0.5  # the online net picks action 1; the target net values it at 0.5, not max 4
    # overestimation: four actions all worth 0, two independent noisy estimates
    g = gen(16)
    q1, q2 = torch.randn(100_000, 4, generator=g), torch.randn(100_000, 4, generator=g)
    z = torch.zeros(100_000)
    plain = iv_dqn_target.dqn_targets(lambda s: q2, z, None, z, 1.0)
    double = iv_double_dqn.double_dqn_targets(lambda s: q1, lambda s: q2, z, None, z, 1.0)
    assert abs(float(plain.mean()) - 1.029) < 0.01 and abs(float(double.mean())) < 0.01


def test_q17():
    mix, sched, model = oracle("gaussian")
    x0 = mix.sample(4096, gen(17)).double()
    ours = iv_ddpm_loss.ddpm_loss(lambda x, t: model(x, t), sched.alpha_bar, x0, gen(18))
    lab = diffusion.diffusion_loss(model, sched, x0, gen(18))
    assert torch.allclose(ours, lab, rtol=1e-12)
    worse = iv_ddpm_loss.ddpm_loss(lambda x, t: model(x, t) + 0.1, sched.alpha_bar, x0, gen(18))
    assert torch.allclose(worse - ours, torch.tensor(0.01, dtype=torch.float64), atol=2e-3)


def test_q18():
    mix, sched, model = oracle("two_modes")
    x = torch.randn(64, 2, generator=gen(18), dtype=torch.float64)
    for k in (1000, 500, 2, 1):
        ours = iv_ddpm_step.ddpm_step(lambda x, t: model(x, t), sched.betas, x, k, gen(19))
        lab = diffusion.ddpm_step(model, sched, x, k, gen(19))
        assert torch.allclose(ours, lab, atol=1e-10), k
    # no noise at k = 1: two generators give the same point
    a = iv_ddpm_step.ddpm_step(lambda x, t: model(x, t), sched.betas, x, 1, gen(1))
    assert torch.equal(a, iv_ddpm_step.ddpm_step(lambda x, t: model(x, t), sched.betas, x, 1, gen(2)))


def test_q19():
    calls = []

    def model(x, t, cond):
        calls.append(len(x))
        return x * cond[:, None].float() + t[:, None]

    x, t, cond = torch.randn(5, 2, generator=gen(19)), torch.rand(5, generator=gen(20)), torch.tensor([1, 2, 3, 1, 2])
    null = 0
    e_c, e_u = model(x, t, cond), model(x, t, torch.zeros_like(cond))
    calls.clear()
    for w in (0.0, 1.0, 3.0):
        assert torch.allclose(iv_cfg.guided_eps(model, x, t, cond, null, w), e_u + w * (e_c - e_u))
    assert calls == [10, 10, 10]  # one batched call per step
    dropped = iv_cfg.drop_labels(torch.ones(100_000, dtype=torch.long), null, 0.1, gen(21))
    assert abs(float((dropped == null).float().mean()) - 0.1) < 0.005


def test_q20():
    mix = toy2d.mixture("two_modes")
    v = toy2d.velocity_oracle(mix)
    x0 = mix.sample(4096, gen(20)).double()
    ours = iv_fm_loss.fm_loss(lambda x, t: v(x, t), x0, gen(21))
    lab = flowmatch.fm_loss(v, x0, gen(21))
    assert torch.allclose(ours, lab, rtol=1e-12)
    # the exact velocity is the minimiser: any shift costs its square, and the reversed target is far off
    shifted = iv_fm_loss.fm_loss(lambda x, t: v(x, t) + 0.2, x0, gen(21))
    assert abs(float(shifted - ours) - 0.04) < 0.01
    t, noise = torch.rand(4096, generator=gen(22)), torch.randn(4096, 2, generator=gen(23), dtype=torch.float64)
    x_t, target = flowmatch.linear_path(x0, noise, t)
    assert float(((v(x_t, t) + target) ** 2).mean()) > 4 * float(ours)


def test_q21():
    mix, sched, model = oracle("gaussian")
    x = torch.randn(64, 2, generator=gen(21), dtype=torch.float64)
    for k, kp in ((1000, 980), (500, 300), (20, 0)):
        ours = iv_ddim.ddim_step(lambda x, t: model(x, t), sched.alpha_bar, x, k, kp)
        lab = diffusion.ddim_step(model, sched, x, k, kp, gen(0), eta=0.0)
        assert torch.allclose(ours, lab, atol=1e-10)
    xT = torch.randn(4000, 2, generator=gen(22), dtype=torch.float64)
    out = iv_ddim.ddim_sample(lambda x, t: model(x, t), sched.alpha_bar, xT, 50)
    assert torch.equal(out, iv_ddim.ddim_sample(lambda x, t: model(x, t), sched.alpha_bar, xT, 50))
    assert (out.mean(0) - torch.tensor([1.0, -0.5], dtype=torch.float64)).abs().max() < 0.03
    # data N(m, 0.25 I): the exact flow scales the noise by 0.5; 50 deterministic steps shrink it to 0.472
    scale = out.std(0) / xT.std(0)
    assert (scale - 0.472).abs().max() < 0.003
    fine = iv_ddim.ddim_sample(lambda x, t: model(x, t), sched.alpha_bar, xT, 1000)
    assert ((fine.std(0) / xT.std(0)) - 0.4985).abs().max() < 0.001
    # first order: the error against the exact affine map falls about five times from 200 to 1000 steps
    ab_T = float(sched.alpha_bar[-1])
    m = torch.tensor([1.0, -0.5], dtype=torch.float64)
    exact = m + 0.5 * (xT - math.sqrt(ab_T) * m) / math.sqrt(0.25 * ab_T + 1 - ab_T)
    mid = iv_ddim.ddim_sample(lambda x, t: model(x, t), sched.alpha_bar, xT, 200)
    assert 4.5 < float((mid - exact).abs().max() / (fine - exact).abs().max()) < 4.9
    assert torch.allclose(out, diffusion.ddim_sample(model, sched, (4000, 2), gen(0), 50, x_T=xT), atol=1e-10)


def test_q22():
    mix = toy2d.mixture("gaussian")
    v = toy2d.velocity_oracle(mix)
    z = torch.randn(2000, 2, generator=gen(22), dtype=torch.float64)
    exact = mix.means[0] + 0.5 * z  # for one Gaussian the flow maps noise z to m + sigma z
    err = {(m, n): float((iv_ode.integrate(v, z, n, m) - exact).abs().max()) for m in ("euler", "heun")
           for n in (10, 20, 40)}
    assert 1.8 < err["euler", 10] / err["euler", 20] < 2.2 and 1.8 < err["euler", 20] / err["euler", 40] < 2.2
    assert 3.5 < err["heun", 20] / err["heun", 40] < 4.2 and err["heun", 10] < err["euler", 40] / 10
    # wrong: the end of the last step computed as t + h lands a hair above 0, where the exact velocity divides by t
    t_last, h = 1.0 - 19 / 20, -1.0 / 20
    assert 0 < t_last + h < 1e-16
    assert torch.allclose(iv_ode.integrate(v, z, 10, "heun"), flowmatch.ode_sample(v, z.shape, gen(0), 10, "heun",
                                                                                     x_init=z), atol=1e-10)


def test_q23():
    sched = diffusion.linear_schedule(1000)
    g = gen(23)
    x0, eps = torch.randn(5, 2, generator=g, dtype=torch.float64), torch.randn(5, 2, generator=g, dtype=torch.float64)
    for k in (1, 300, 1000):
        ab = float(sched.alpha_bar[k])
        a, s = math.sqrt(ab), math.sqrt(1 - ab)
        x = a * x0 + s * eps
        kk = torch.full((5,), k)
        outs = {"eps": eps, "x0": x0, "v": a * eps - s * x0}
        for tgt, out in outs.items():
            assert torch.allclose(iv_param.to_x0(out, x, a, s, tgt), x0, atol=1e-9)
            assert torch.allclose(iv_param.to_eps(out, x, a, s, tgt), eps, atol=1e-6)
            assert torch.allclose(iv_param.to_x0(out, x, a, s, tgt), diffusion.predict_x0(sched, x, kk, out, tgt))
    # zero terminal SNR: at k = T there is no signal, so only "v" and "x0" models can give x0
    z = diffusion.zero_terminal_snr(sched)
    assert float(z.alpha_bar[-1]) == 0.0
    with pytest.raises(ValueError):
        iv_param.to_x0(eps, eps, 0.0, 1.0, "eps")
    assert torch.allclose(iv_param.to_x0(-x0, eps, 0.0, 1.0, "v"), x0)


def test_q24():
    model = vae.MLPVAE(16, 3, width=32, seed=24)
    x = (torch.rand(32, 16, generator=gen(24)) < 0.3).float()
    ours = iv_elbo.neg_elbo(model.encode, model.decode, x, gen(25))
    lab = vae.elbo_terms(model, x, gen(25))
    assert torch.allclose(ours, lab["loss"], atol=1e-5)
    ours.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    # wrong: a mean over pixels divides the reconstruction term by 16, so the KL weighs 16 times more
    mean, logvar = model.encode(x)
    rec = F.binary_cross_entropy_with_logits(model.decode(mean), x, reduction="none")
    assert torch.allclose(rec.mean(1) * 16, rec.sum(1))


def test_q25():
    g = gen(25)
    T, N = 7, 3
    r, v, nv = (torch.randn(T, N, generator=g, dtype=torch.float64) for _ in range(3))
    term = torch.zeros(T, N, dtype=torch.bool)
    trunc = torch.zeros(T, N, dtype=torch.bool)
    term[2, 0], trunc[4, 1], term[5, 2], trunc[1, 2] = True, True, True, True
    adv, ret = iv_gae_batch.gae(r, v, nv, term, trunc, 0.99, 0.95)
    la, lr = rl_ppo.gae(r, v, nv, term, term | trunc, 0.99, 0.95)
    assert torch.allclose(adv, la) and torch.allclose(ret, lr)
    # wrong 1: a truncation treated as a termination drops the bootstrap at t = 4 in env 1
    a1, _ = iv_gae_batch.gae(r, v, nv, term | trunc, torch.zeros_like(trunc), 0.99, 0.95)
    assert not torch.isclose(a1[4, 1], adv[4, 1]) and torch.allclose(a1[:, 0], adv[:, 0])
    # wrong 2: no cut of the trace at a truncation lets the next episode's errors leak back
    a2, _ = iv_gae_batch.gae(r, v, nv, term, torch.zeros_like(trunc), 0.99, 0.95)
    assert not torch.isclose(a2[4, 1], adv[4, 1])


def test_q26():
    assert iv_uct.uct_select([3, 0, 2], [1.0, 0.0, 2.0], 1.4) == 1
    assert iv_uct.uct_select([2, 2], [1.0, 1.0], 1.4) == 0  # tie: lowest index
    n, w = [10, 5], [6.0, 2.0]
    s = [w[i] / n[i] + 1.4 * math.sqrt(math.log(15) / n[i]) for i in range(2)]
    assert iv_uct.uct_select(n, w, 1.4) == int(np.argmax(s)) == 1  # fewer visits win here
    rng = np.random.default_rng(26)
    p, n, w = [0.2, 0.5, 0.8], [0, 0, 0], [0.0, 0.0, 0.0]
    for _ in range(3000):
        i = iv_uct.uct_select(n, w, math.sqrt(2))
        n[i] += 1
        w[i] += float(rng.random() < p[i])
    assert n == [30, 82, 2888], n  # 96 % of the pulls on the best arm


def nstep_ref(r, boot, term, trunc, gamma, n, t):
    """The recursive definition, as a second route."""
    if term[t]:
        return r[t]
    if trunc[t] or n == 1 or t == len(r) - 1:
        return r[t] + gamma * boot[t]
    return r[t] + gamma * nstep_ref(r, boot, term, trunc, gamma, n - 1, t + 1)


def test_q27():
    rng = np.random.default_rng(27)
    r, boot = rng.normal(size=12), rng.normal(size=12)
    term, trunc = np.zeros(12, bool), np.zeros(12, bool)
    term[4], trunc[8] = True, True
    for n in (1, 3, 5, 20):
        y = iv_nstep.nstep_targets(r, boot, term, trunc, 0.9, n)
        assert np.allclose(y, [nstep_ref(r, boot, term, trunc, 0.9, n, t) for t in range(12)])
    one = iv_nstep.nstep_targets(r, boot, term, trunc, 0.9, 1)
    assert np.allclose(one, r + 0.9 * (1 - term) * boot)
    y3 = iv_nstep.nstep_targets(r, boot, term, trunc, 0.9, 3)
    assert np.isclose(y3[3], r[3] + 0.9 * r[4])  # stops at the termination, no bootstrap
    assert np.isclose(y3[0], r[0] + 0.9 * r[1] + 0.81 * r[2] + 0.729 * boot[2])


def positions():
    out, rng = [], random.Random(28)
    while len(out) < 12:
        g = rl_games.ConnectK()
        for _ in range(rng.randint(2, 5)):
            g = g.play(rng.choice(g.legal()))
            if g.winner() is not None:
                break
        values = rl_games.move_values(g) if g.winner() is None else {}
        if values and len(set(values.values())) > 1:  # only positions where the choice matters
            out.append((g, values))
    return out


def test_q28():
    pos = positions()
    for g, values in pos:
        move = iv_mcts.mcts(g, 3000, 1.0, random.Random(1))
        assert values[move] == max(values.values()), (str(g), move, values)

    def score(mod, sims, seeds):  # positions where the move is a best one, over several seeds
        return sum(values[mod.mcts(g, sims, 1.0, random.Random(s))] == max(values.values())
                   for s in range(seeds) for g, values in pos)

    # wrong: the terminal value from the winner's view; the search plays for the opponent
    term = patched("iv_mcts", "return -abs(g.winner())", "return abs(g.winner())")
    assert score(term, 3000, 1) == 1  # 11 of the 12 positions wrong
    # wrong: the rollout's result negated once too often; deep searches reach the terminals and hide it,
    # so it is shown at 50 simulations, where the rollouts decide
    roll = patched("iv_mcts", "else -sign * 1.0", "else sign * 1.0")
    assert score(iv_mcts, 50, 5) >= 50 and score(roll, 50, 5) <= 30


def test_q29():
    mix, sched, model = oracle("two_modes")
    x = iv_ddpm_sample.ddpm_sample(lambda x, t: model(x, t), sched.betas, (3000, 2), gen(29))
    right = x[:, 0] > 0
    assert abs(float(right.double().mean()) - 0.2) < 0.03
    assert abs(float(x[right, 0].std()) - 0.3) < 0.03 and abs(float(x[~right, 0].std()) - 0.3) < 0.02
    assert toy2d.modes_covered(x, mix)["modes"] == 2
    # wrong: the posterior mean alone, with no noise added, collapses each mode
    y = torch.randn(3000, 2, generator=gen(29), dtype=torch.float64)
    ab = sched.alpha_bar
    for k in range(1000, 0, -1):
        beta = float(sched.betas[k])
        eps = model(y, torch.full((3000,), k / 1000, dtype=torch.float32))
        y = (y - beta / math.sqrt(1 - float(ab[k])) * eps) / math.sqrt(1 - beta)
    assert float((y[:, 0] > 0).double().mean()) == 0.0  # the small mode is lost entirely
    assert float(y[:, 0].std()) < 0.002  # and everything lands on one point of the large mode


def class_model():
    mix, sched, _ = oracle("two_modes")
    parts = [toy2d.diffusion_oracle(mix, sched)] + [
        toy2d.diffusion_oracle(toy2d.Mixture(torch.ones(1, dtype=torch.float64), mix.means[i:i + 1],
                                             mix.stds[i:i + 1]), sched) for i in range(2)]

    def model(x, t, cond):  # cond 0 = the null label; 1 and 2 the two modes
        out = torch.empty_like(x)
        for c in cond.unique().tolist():
            rows = cond == c
            out[rows] = parts[c](x[rows], t[rows])
        return out
    return sched, model


def test_q30():
    sched, model = class_model()
    cond = torch.full((2000,), 2)  # ask for the small mode, at +1.5
    res = {w: iv_cfg_sample.cfg_sample(model, sched.betas, cond, 0, w, gen(30)) for w in (0.0, 1.0, 3.0)}
    assert abs(float((res[0.0][:, 0] > 0).double().mean()) - 0.2) < 0.03  # w = 0 ignores the label
    assert float((res[1.0][:, 0] > 0).double().mean()) == 1.0
    assert abs(float(res[1.0][:, 0].std()) - 0.3) < 0.03
    # w = 3 pushes away from the other mode: the mean moves out, the spread hardly changes
    assert float((res[3.0][:, 0] > 0).double().mean()) == 1.0
    assert float(res[3.0][:, 0].mean()) - float(res[1.0][:, 0].mean()) > 0.07
    assert abs(float(res[3.0][:, 0].std()) - float(res[1.0][:, 0].std())) < 0.02


def test_q_count():
    names = [n for n in globals() if n.startswith("test_q") and n[6:].isdigit()]
    assert sorted(int(n[6:]) for n in names) == list(range(1, 31))


def test_line_widths():
    for path in (Path(__file__).resolve().parents[1] / "python").glob("iv_*.py"):
        lines = path.read_text().splitlines()
        assert max(map(len, lines)) <= 88 and len(lines) <= 40, path.name
