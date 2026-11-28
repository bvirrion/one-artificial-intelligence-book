"""Exact mechanics behind the answers of Book 21, chapter 7: Bradley-Terry and DPO losses and gradients by
autograd, KL estimators on seeded samples, the KL-regularised optimum in closed form, a seeded toy policy over
responses with shared features under DPO, label noise in pairwise fits, best-of-n, and the arithmetic of
refusal thresholds and sycophancy."""
import math

import numpy as np
import torch
import torch.nn.functional as F


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def logit(p):
    return math.log(p / (1 - p))


def bt(r_chosen: float, r_rejected: float):
    """Bradley-Terry: probability, loss and gradients with respect to both rewards, by autograd."""
    rc = torch.tensor(r_chosen, requires_grad=True, dtype=torch.float64)
    rr = torch.tensor(r_rejected, requires_grad=True, dtype=torch.float64)
    loss = -F.logsigmoid(rc - rr)
    loss.backward()
    return float(torch.sigmoid(rc - rr).detach()), float(loss.detach()), float(rc.grad), float(rr.grad)


def dpo(dc: float, dr: float, beta: float):
    """DPO on one pair, with dc and dr the policy-minus-reference log-probabilities of the chosen and rejected
    replies. Returns the loss, the gradient weight sigma(-beta * margin) and the gradients with respect to dc, dr."""
    c = torch.tensor(dc, requires_grad=True, dtype=torch.float64)
    r = torch.tensor(dr, requires_grad=True, dtype=torch.float64)
    loss = -F.logsigmoid(beta * (c - r))
    loss.backward()
    return float(loss.detach()), sigmoid(-beta * (dc - dr)), float(c.grad), float(r.grad)


def kl_estimators(p, q, n=100_000, seed=0):
    """Samples from p; the per-sample estimators of KL(p || q) with r = q(x)/p(x): k1 = -log r and
    k3 = (r - 1) - log r. Returns the exact KL, the means of k1 and k3, their standard deviations and the share of
    negative k1 samples."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    rng = np.random.default_rng(seed)
    x = rng.choice(len(p), n, p=p)
    r = q[x] / p[x]
    k1, k3 = -np.log(r), (r - 1) - np.log(r)
    exact = float((p * np.log(p / q)).sum())
    return exact, float(k1.mean()), float(k3.mean()), float(k1.std()), float(k3.std()), float((k1 < 0).mean())


def tilted(ref, reward, beta):
    """The optimum of E[r] - beta KL(pi || ref): pi proportional to ref * exp(r / beta). Returns pi, E[r], KL."""
    ref, reward = np.asarray(ref, float), np.asarray(reward, float)
    w = ref * np.exp(reward / beta)
    pi = w / w.sum()
    return pi, float(pi @ reward), float((pi * np.log(pi / ref)).sum())


def dpo_toy(responses=40, dim=8, similarity=0.9, steps=200, lr=0.5, beta=0.1, seed=0):
    """A policy over `responses` whole replies, with logits theta . phi(y) and the reference at theta = 0. The chosen
    and rejected replies share most of their features (cosine `similarity`). Train DPO on that one pair. Returns the
    change in log-probability of the chosen and rejected replies, and the final margin."""
    g = torch.Generator().manual_seed(seed)
    phi = torch.randn(responses, dim, generator=g, dtype=torch.float64)
    base = phi[0] / phi[0].norm()
    noise = torch.randn(dim, generator=g, dtype=torch.float64)
    noise = noise - (noise @ base) * base
    noise = noise / noise.norm()
    phi[1] = phi[0].norm() * (similarity * base + math.sqrt(1 - similarity**2) * noise)
    theta = torch.zeros(dim, dtype=torch.float64, requires_grad=True)
    ref = torch.log_softmax(phi @ torch.zeros(dim, dtype=torch.float64), 0)
    opt = torch.optim.SGD([theta], lr=lr)
    for _ in range(steps):
        lp = torch.log_softmax(phi @ theta, 0)
        loss = -F.logsigmoid(beta * ((lp[0] - ref[0]) - (lp[1] - ref[1])))
        opt.zero_grad()
        loss.backward()
        opt.step()
    lp = torch.log_softmax(phi @ theta, 0).detach()
    return float(lp[0] - ref[0]), float(lp[1] - ref[1]), float((lp[0] - ref[0]) - (lp[1] - ref[1]))


def dpo_toy_share(trials=1000, **kw):
    """Over seeded toys, the share in which the chosen reply's log-probability fell, and in which both fell."""
    out = [dpo_toy(seed=s, **kw) for s in range(trials)]
    chosen_fell = np.mean([c < 0 for c, _, _ in out])
    both = np.mean([c < 0 and r < 0 for c, r, _ in out])
    return float(chosen_fell), float(both), out


def noisy_margin(m, eps):
    """The margin a Bradley-Terry fit recovers when labels are flipped with probability eps."""
    p = (1 - eps) * sigmoid(m) + eps * sigmoid(-m)
    return logit(p)


def best_of_n(n, trials=200_000, seed=0):
    """Expected maximum of n standard normal rewards, by quadrature and simulated, and the KL of best-of-n to the
    base policy, log n - (n - 1) / n."""
    x = np.linspace(-10, 10, 200_001)
    pdf = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    exact = float(np.sum(x * n * pdf * cdf ** (n - 1)) * (x[1] - x[0]))
    rng = np.random.default_rng(seed)
    simulated = float(rng.standard_normal((trials, n)).max(1).mean())
    return exact, simulated, math.log(n) - (n - 1) / n


def agreement_to_truth(human_human: float) -> float:
    """Accuracy a of each rater against the truth, if two independent raters agree with probability
    a^2 + (1 - a)^2."""
    return (1 + math.sqrt(2 * human_human - 1)) / 2


def judge_accuracy(judge_human: float, a: float) -> float:
    """Accuracy b of a judge against the truth, from its agreement with one rater of accuracy a,
    ab + (1 - a)(1 - b) = judge_human, errors independent."""
    return (judge_human - (1 - a)) / (2 * a - 1)


def refusal_cost(prevalence, recall, fpr, miss_cost, n=1000):
    missed = n * prevalence * (1 - recall)
    benign_refused = n * (1 - prevalence) * fpr
    return missed, benign_refused, miss_cost * missed + benign_refused


def ensemble_bon(n=16, models=5, shared=0.0, trials=100_000, seed=0):
    """Best-of-n chosen by a proxy reward = true reward + error, with true rewards and errors standard normal. Each
    of `models` reward models has an error whose variance is split into a part shared by all models (`shared`) and an
    independent part. Returns the true reward gained choosing by one model, the gain that model reports for its own
    choice, and the true reward gained choosing by the mean of all the models."""
    rng = np.random.default_rng(seed)
    true = rng.standard_normal((trials, n))
    common = rng.standard_normal((trials, n)) * math.sqrt(shared)
    own = rng.standard_normal((models, trials, n)) * math.sqrt(1 - shared)
    proxies = true + common + own
    rows = np.arange(trials)
    one = proxies[0].argmax(1)
    mean = proxies.mean(0).argmax(1)
    return float(true[rows, one].mean()), float(proxies[0][rows, one].mean()), float(true[rows, mean].mean())
