"""Exact mechanics behind the answers of Book 21, chapter 8: pass at k over mixtures of problems, majority and
plurality votes, group-relative advantages, the cost of all-equal groups, a straggler-bound rollout step, policy
sharpening against pass at k, a seeded verifier with planted false positives and a toy policy that learns to exploit
it, best-of-k through an imperfect verifier, adaptive sampling budgets, and majority vote used as a reward."""
import math

import numpy as np


def pass_at_k(ps, k):
    ps = np.asarray(ps, float)
    return float(np.mean(1 - (1 - ps) ** k))


def majority_binary(p, n):
    """Probability that more than half of n independent votes, each right with probability p, are right (n odd)."""
    return sum(math.comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(n // 2 + 1, n + 1))


def plurality(p_right, wrong, n, trials=200_000, seed=0):
    """Plurality vote of n samples: answer 0 is right with probability p_right, the wrong answers have the
    probabilities in `wrong`. Ties are broken uniformly at random. Returns the probability the vote is right."""
    rng = np.random.default_rng(seed)
    probs = np.array([p_right, *wrong])
    probs = probs / probs.sum()
    counts = rng.multinomial(n, probs, size=trials)
    top = counts.max(1, keepdims=True)
    tied = counts == top
    right = tied[:, 0] / tied.sum(1)
    return float(right.mean())


def group_advantages(rewards, eps=0.0):
    r = np.asarray(rewards, float)
    return (r - r.mean()) / (r.std() + eps)


def samples_per_useful_prompt(p, g):
    """Samples generated per prompt whose group of g has both outcomes, with success probability p."""
    useful = 1 - p**g - (1 - p) ** g
    return g / useful, useful


def straggler(n=4096, median=1500, sigma=0.8, cap=16_384, steps=200, seed=0):
    """Lengths log-normal with the given median and spread, capped. For a synchronous batch of n replies: mean
    length, mean of the batch maximum, and the share of decoding slots doing useful work (mean / max)."""
    rng = np.random.default_rng(seed)
    lengths = np.minimum(median * np.exp(sigma * rng.standard_normal((steps, n))), cap)
    return float(lengths.mean()), float(lengths.max(1).mean()), float((lengths.mean(1) / lengths.max(1)).mean())


def sharpen(p, a):
    """A policy sharpened towards its own most likely outcome: success p becomes p^a / (p^a + (1-p)^a)."""
    return p**a / (p**a + (1 - p) ** a)


def sharpening(a=3.0, problems=10_000, alpha=1.2, beta=0.8, seed=0):
    """Per-problem success rates drawn from Beta(alpha, beta), seeded; pass at 1 and 64 before and after sharpening."""
    rng = np.random.default_rng(seed)
    p = rng.beta(alpha, beta, problems)
    q = sharpen(p, a)
    return pass_at_k(p, 1), pass_at_k(p, 64), pass_at_k(q, 1), pass_at_k(q, 64)


def verify(correct, hedged, rng, fp=0.02, fp_hedge=0.8):
    """A planted verifier: right answers always pass; a wrong single answer passes with probability fp; a hedged
    reply, listing several candidates, passes with probability fp_hedge although it answers nothing."""
    u = rng.random(correct.shape)
    return np.where(hedged, u < fp_hedge, correct | (u < fp))


def exploit_toy(steps=100, group=16, prompts=32, lr=0.5, solve=0.3, start=-3.0, seed=0):
    """A two-action policy per reply: answer (right with probability `solve`) or hedge (list candidates). Trained by
    REINFORCE with group-relative advantages against the planted verifier. Returns per step: probability of hedging,
    the verifier's mean reward, and the true accuracy of the samples."""
    rng = np.random.default_rng(seed)
    logit = start
    out = []
    for _ in range(steps):
        p_hedge = 1 / (1 + math.exp(-logit))
        hedged = rng.random((prompts, group)) < p_hedge
        correct = (~hedged) & (rng.random((prompts, group)) < solve)
        reward = verify(correct, hedged, rng).astype(float)
        adv = (reward - reward.mean(1, keepdims=True)) / (reward.std(1, keepdims=True) + 1e-6)
        score = np.where(hedged, 1 - p_hedge, -p_hedge)
        logit += lr * float((adv * score).mean())
        out.append((p_hedge, float(reward.mean()), float(correct.mean())))
    return out


def best_of_k_verified(p, k, fn=0.1, fp=0.05):
    """Draw k replies, keep those the verifier accepts, return one of them at random (fail if none). Exact accuracy."""
    a_right, a_wrong = p * (1 - fn), (1 - p) * fp
    accept = a_right + a_wrong
    return (1 - (1 - accept) ** k) * a_right / accept


def best_of_k_sim(p, k, fn=0.1, fp=0.05, trials=200_000, seed=0):
    rng = np.random.default_rng(seed)
    right = rng.random((trials, k)) < p
    ok = np.where(right, rng.random((trials, k)) >= fn, rng.random((trials, k)) < fp)
    n_ok = ok.sum(1)
    n_right_ok = (ok & right).sum(1)
    return float(np.where(n_ok > 0, n_right_ok / np.maximum(n_ok, 1), 0).mean())


def allocation(budget_per_problem=16, problems=1000, alpha=0.3, beta=2.0, seed=0):
    """Seeded per-problem success rates from Beta(alpha, beta) and a perfect verifier. Uniform: each problem gets
    the same number of samples. Adaptive: sample every unsolved problem once per round until the budget is spent.
    Returns the solved shares of both and the share of problems with p < 0.01."""
    rng = np.random.default_rng(seed)
    p = rng.beta(alpha, beta, problems)
    uniform = float(np.mean((rng.random((problems, budget_per_problem)) < p[:, None]).any(1)))
    budget = budget_per_problem * problems
    solved = np.zeros(problems, bool)
    while budget > 0:
        todo = np.flatnonzero(~solved)
        if len(todo) == 0:
            break
        todo = todo[:budget]
        solved[todo] |= rng.random(len(todo)) < p[todo]
        budget -= len(todo)
    return uniform, float(solved.mean()), float((p < 0.01).mean())


def majority_reward(p_right=0.35, p_mode=0.40, others=10, n=16, trials=200_000, seed=0):
    """Majority of n samples used as a label: probability it names the right answer and the wrong mode, when the
    rest of the probability is spread over `others` wrong answers."""
    rest = (1 - p_right - p_mode) / others
    probs = np.array([p_right, p_mode] + [rest] * others)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, probs, size=trials)
    top = counts.max(1, keepdims=True)
    tied = counts == top
    share = tied / tied.sum(1, keepdims=True)
    return float(share[:, 0].mean()), float(share[:, 1].mean())


def eval_se(ps, samples):
    """Standard error of a benchmark's mean pass at 1 estimated with `samples` draws per problem."""
    ps = np.asarray(ps, float)
    return math.sqrt((ps.var() + np.mean(ps * (1 - ps)) / samples) / len(ps))
