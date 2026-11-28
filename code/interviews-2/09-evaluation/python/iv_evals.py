"""Exact mechanics behind the answers of Book 21, chapter 9: corrected pass rates under grader error, pass^k over
mixtures and from few trials, clustered benchmarks simulated with seeds and measured with lab.evalstats, grader
noise, multiple-comparison corrections, n-gram survival under paraphrase, and the arithmetic of release gates."""
import math

import numpy as np
from lab import evalstats
from scipy import stats


def corrected_rate(measured, sensitivity, specificity):
    """The true pass rate behind a measured one, for a grader with the given sensitivity and specificity."""
    return (measured + specificity - 1) / (sensitivity + specificity - 1)


def corrected_interval(measured=0.70, items=2000, sens=0.95, spec=0.85, audit_pass=100, audit_fail=100,
                       draws=20_000, seed=0):
    """Seeded parametric bootstrap of the corrected rate: the measured rate from `items` gradings, sensitivity and
    specificity from an audit of `audit_pass` truly passing and `audit_fail` truly failing items."""
    rng = np.random.default_rng(seed)
    m = rng.binomial(items, measured, draws) / items
    se_ = rng.binomial(audit_pass, sens, draws) / audit_pass
    sp = rng.binomial(audit_fail, spec, draws) / audit_fail
    est = corrected_rate(m, se_, sp)
    naive = rng.binomial(items, measured, draws) / items
    return np.percentile(est, [2.5, 97.5]).tolist(), np.percentile(naive, [2.5, 97.5]).tolist()


def ngram_survival(change, n=13, length=200):
    """Each token is changed with probability `change`: the chance an n-gram survives whole, and the expected
    number of surviving n-grams of an item of `length` tokens."""
    s = (1 - change) ** n
    return s, s * (length - n + 1)


def design_effect(m, icc):
    return 1 + (m - 1) * icc


def clustered_benchmark(passages=100, per=10, sd_passage=1.0, gap=0.2, seed=0):
    """Two models answer `per` questions on each of `passages` passages. A passage's difficulty is shared by its
    questions and by both models; model B has a small edge on some passages only (passage-level effect). Returns
    the paired difference with naive and clustered intervals from lab.evalstats."""
    rng = np.random.default_rng(seed)
    difficulty = np.repeat(rng.normal(0, sd_passage, passages), per)
    edge = np.repeat(rng.normal(gap, 1.0, passages), per)
    item = rng.normal(0, 0.5, passages * per)
    base = difficulty + item
    a = (rng.random(passages * per) < 1 / (1 + np.exp(-base))).astype(float)
    b = (rng.random(passages * per) < 1 / (1 + np.exp(-(base + edge)))).astype(float)
    clusters = np.repeat(np.arange(passages), per)
    naive = evalstats.paired_diff(b, a)
    clustered = evalstats.paired_diff(b, a, clusters=clusters)
    return naive, clustered


def agent_trials(tasks=50, trials=3, alpha=1.0, beta=1.0, seed=0):
    """Per-task success rates from Beta(alpha, beta), `trials` seeded trials per task. Returns the mean success and
    its naive and task-clustered standard errors."""
    rng = np.random.default_rng(seed)
    p = rng.beta(alpha, beta, tasks)
    x = (rng.random((tasks, trials)) < p[:, None]).astype(float).ravel()
    clusters = np.repeat(np.arange(tasks), trials)
    return float(x.mean()), evalstats.mean_ci(x).se, evalstats.mean_ci(x, clusters=clusters).se


def beta_moment(a, b, k):
    return math.prod((a + i) / (a + b + i) for i in range(k))


def pass_hat_k_plugin(a=2.0, b=1.0, k=5, n=3):
    """For tasks with rates from Beta(a, b): the true mean of p^k, the mean rate to the k, and the expected value of
    the per-task plug-in (c/n)^k from n trials, exactly."""
    plug = 0.0
    for c in range(n + 1):
        # E[C(n,c) p^c (1-p)^(n-c)] under Beta(a, b), by the beta-binomial law
        w = math.comb(n, c) * math.exp(math.lgamma(a + c) + math.lgamma(b + n - c) - math.lgamma(a + b + n)
                                       - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))
        plug += w * (c / n) ** k
    return beta_moment(a, b, k), (a / (a + b)) ** k, plug


def membership_z(items=500, hits=61, options=4):
    p0 = 1 / math.factorial(options)
    mean = items * p0
    return (hits - mean) / math.sqrt(items * p0 * (1 - p0)), mean


def order_probability(p_top=0.95, p_second=0.945, items=1000, discordant=None):
    """Probability that a benchmark ranks the better of two models first: independent errors, or paired with the
    given share of discordant items."""
    gap = p_top - p_second
    if discordant is None:
        se = math.sqrt((p_top * (1 - p_top) + p_second * (1 - p_second)) / items)
    else:
        se = math.sqrt((discordant - gap**2) / items)
    return float(stats.norm.cdf(gap / se)), se


def judge_calls(item_var=1.0, judge_var=1.0, item_cost=1.0, call_cost=0.3, calls=(1, 2, 3, 4)):
    """Variance per unit cost of a mean score with j judge calls per item, relative units."""
    return {j: (item_var + judge_var / j) * (item_cost + call_cost * j) for j in calls}


def two_proportions(p1, p2, n, deff=1.0):
    se = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n * deff)
    return (p2 - p1) / se, se


def horizon(points):
    """Least-squares slope of log success against steps through the origin, and the 50 % horizon."""
    x = np.array([s for s, _ in points], float)
    y = np.log([p for _, p in points])
    slope = float((x @ y) / (x @ x))
    return math.exp(slope), math.log(0.5) / slope
