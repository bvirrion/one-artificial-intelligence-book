"""Every number in the answers of Book 21, chapter 23 (Research Judgement): the value of information of small
experiments, Bayesian updates on partial evidence, the chance that two noisy runs agree to four decimals, a mixture
paradox, exact tests on a few discordant items, stopping rules, diminishing gains, proxy runs that rank recipes, and
choosing experiments under a compute budget. Seeded simulations check the formulas."""
import itertools
import math

import numpy as np


def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# q1: which experiment first.
def change_per_hour(options=(("A", 2, 0.30), ("B", 20, 0.60), ("C", 200, 0.90))):
    return {name: p / hours for name, hours, p in options}


# q2: tokens per byte as a free test.
def tokenizer(old=0.30, new=0.24):
    return 1 - new / old, old / new - 1


# q4: test where the prediction is largest.
def z_at(gain, se=0.7):
    return gain / se


# q5: the value of an experiment.
def evi(p_reveal=0.4, gain=0.03, run=2e6, cost=2e4):
    value = p_reveal * gain * run
    return value, value - cost


# q6: what a small test does to belief.
def posterior(prior=0.3, power=0.7, false_pos=0.1):
    pos = prior * power / (prior * power + (1 - prior) * false_pos)
    neg = prior * (1 - power) / (prior * (1 - power) + (1 - prior) * (1 - false_pos))
    return pos, neg


# q7: a loss below the floor.
def bernoulli_entropy(p=0.1):
    return -(p * math.log(p) + (1 - p) * math.log(1 - p))


# q8: two noisy runs agreeing to four decimals.
def agree_chance(sd=0.3, tol=1e-4):
    s = sd * math.sqrt(2)
    return 2 * phi(tol / s) - 1


# q9: a seed that disagrees.
def t_summary(xs, t):
    x = np.asarray(xs, float)
    m, s = float(x.mean()), float(x.std(ddof=1))
    h = t * s / math.sqrt(len(x))
    return m, s, m - h, m + h


# q10: better on each subset, worse overall.
def mixture(method=((800, 0.50), (200, 0.90)), baseline=((200, 0.45), (800, 0.85))):
    def overall(parts):
        return sum(n * a for n, a in parts) / sum(n for n, _ in parts)

    return overall(method), overall(baseline)


# q11: an exact test on discordant items.
def sign_test(wins=7, losses=4):
    n = wins + losses
    k = max(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2**n
    return min(1.0, 2 * tail)


# q13: tokens per parameter.
def tokens_per_param(params, tokens):
    return tokens / params


# q14: sunk cost.
def continue_or_switch(p_now=0.2, value=10.0, months_left=1.0, alt_p=0.3, alt_value=4.0, alt_months=1.0):
    return p_now * value / months_left, alt_p * alt_value / alt_months


# q15: three negatives in a row.
def killed_by_streak(p_pos=0.6, streak=3, tests=10, trials=200_000, seed=0):
    rng = np.random.default_rng(seed)
    neg = rng.random((trials, tests)) > p_pos
    run = np.zeros(trials, int)
    dead = np.zeros(trials, bool)
    for t in range(tests):
        run = np.where(neg[:, t], run + 1, 0)
        dead |= run >= streak
    return float(dead.mean())


def killed_exact(p_pos=0.6, streak=3, tests=10):
    """Probability of at least `streak` negatives in a row within `tests` trials, by dynamic programming."""
    q = 1 - p_pos
    state = [1.0] + [0.0] * (streak - 1)  # current run of negatives, not yet killed
    dead = 0.0
    for _ in range(tests):
        new = [0.0] * streak
        for r, pr in enumerate(state):
            new[0] += pr * p_pos
            if r + 1 >= streak:
                dead += pr * q
            else:
                new[r + 1] += pr * q
        state = new
    return dead


# q16: ranking projects by value per remaining cost.
PROJECTS = (("retrieval", 0.5, 6.0, 3.0), ("long-context", 0.2, 20.0, 4.0), ("tokenizer", 0.7, 2.0, 1.0))


def rank_projects(projects=PROJECTS):
    return sorted(((p * v / c, name, p * v) for name, p, v, c in projects), reverse=True)


# q17: a gain that halves with every tenfold of compute.
def shrinking(gain0=2.0, at=1e19, per_decade=0.5, cost=0.3):
    out = []
    c = at
    g = gain0
    while g >= cost:
        out.append((c, g))
        c *= 10
        g *= per_decade
    return out, (c, g)


# q18: tuning with diminishing returns.
def tuning_cap(gains=(0.8, 0.3, 0.1)):
    r = gains[-1] / gains[-2]
    rest = gains[-1] * r / (1 - r)
    return r, rest, sum(gains) + rest


# q19: how likely the effect is large enough.
def chance_above(est=0.4, se=0.5, target=1.0):
    return 1 - phi((target - est) / se)


# q20: proxy runs ranking recipes.
def proxy_ranking(n=10, spread=0.5, proxy_sd=0.3, full_sd=0.1, trials=4000, seed=0):
    """True recipe effects with standard deviation `spread`; the proxy measures each with noise `proxy_sd` and a
    shrunken effect (half as large); return the mean Spearman correlation and the chance the proxy's best is the true
    best, with one seeded draw for the chart."""
    rng = np.random.default_rng(seed)
    rhos, top, top3 = [], [], []
    for _ in range(trials):
        true = rng.normal(0, spread, n)
        proxy = 0.5 * true + rng.normal(0, proxy_sd, n)
        rt, rp = true.argsort().argsort(), proxy.argsort().argsort()
        rhos.append(np.corrcoef(rt, rp)[0, 1])
        top.append(true.argmax() == proxy.argmax())
        top3.append(true.argmax() in np.argsort(-proxy)[:3])
    rng = np.random.default_rng(seed + 1)
    true = rng.normal(0, spread, n)
    proxy = 0.5 * true + rng.normal(0, proxy_sd, n)
    full = true + rng.normal(0, full_sd, n)
    return float(np.mean(rhos)), float(np.mean(top)), float(np.mean(top3)), proxy, full


# q21: a learning rate across widths.
def lr_transfer(lr=3e-3, width=512, new_width=4096):
    return lr * width / new_width


# q22: a ladder of scales.
def ladder(target=5000.0, plan=((1000, 20), (100, 8), (10, 2), (1, 1)), budget=10_000.0):
    spent = sum(target / div * n for div, n in plan)
    return spent, budget - spent


# q23: a rehearsal run.
def rehearsal(big=5000.0, fail=0.30, fail_after=0.10, rehearsal=500.0):
    saved = (fail - fail_after) * big
    return saved, saved - rehearsal


# q24: a tested recipe or an exciting one.
def recipe_value(p_transfer, gain, p_fail, rerun_cost=30.0):
    return p_transfer * gain - p_fail * rerun_cost


# q25: choosing experiments under a budget.
EXPERIMENTS = (("data filter", 120, 0.5, 3.0), ("new optimiser", 400, 0.2, 8.0), ("longer context", 300, 0.4, 4.0),
               ("tokenizer", 80, 0.6, 1.5), ("distillation", 500, 0.3, 6.0))


def best_subset(experiments=EXPERIMENTS, budget=1000):
    best = (0.0, (), 0)
    for k in range(len(experiments) + 1):
        for combo in itertools.combinations(experiments, k):
            cost = sum(e[1] for e in combo)
            if cost <= budget:
                ev = sum(e[2] * e[3] for e in combo)
                if ev > best[0] + 1e-12:
                    best = (ev, tuple(e[0] for e in combo), cost)
    greedy, spent = [], 0
    for e in sorted(experiments, key=lambda e: -e[2] * e[3] / e[1]):
        if spent + e[1] <= budget:
            greedy.append(e[0])
            spent += e[1]
    g_ev = sum(e[2] * e[3] for e in experiments if e[0] in greedy)
    return best, (g_ev, tuple(greedy), spent)
