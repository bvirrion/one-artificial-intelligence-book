"""Exact mechanics behind the answers of Book 21, chapter 11, with no hazardous content: classifier cascades and
layered defences at base rates, a seeded toy filter evaded by random search over harmless features, seeded
membership inference with a vulnerable subset, a seeded backdoor planted in a toy classifier, canary exposure, and
differential-privacy accounting with lab.dp."""
import math

import numpy as np
from lab import dp
from scipy import stats
from sklearn.linear_model import LogisticRegression


def cascade(recall_cheap=0.98, flag_share=0.02, tpr=0.9, fpr=0.01, cost_cheap=1.0, cost_big=50.0):
    """A cheap classifier flags a share of traffic, a large one judges only what it flags."""
    return recall_cheap * tpr, flag_share * fpr, cost_cheap + flag_share * cost_big


def evasion(features=50, free=10, budget=5, queries=(1, 10, 100), items=500, seed=0):
    """A seeded logistic filter over binary features. Malicious items set a fixed pattern of 'payload' features; the
    attacker may switch on up to `budget` of `free` harmless features, chosen by random search with a number of
    queries, and wins when the filter's score falls below its threshold (set for 1 % false positives on benign
    items). Returns, per query budget, the share of malicious items that evade, and the filter's catch rate."""
    rng = np.random.default_rng(seed)
    n = 4000
    benign = (rng.random((n, features)) < 0.15).astype(float)
    mal = (rng.random((n, features)) < 0.15).astype(float)
    mal[:, :8] = (rng.random((n, 8)) < 0.7)
    # the harmless 'free' features happen to be more common in benign text: the filter learns them as evidence
    free_idx = np.arange(features - free, features)
    benign[:, free_idx] = rng.random((n, free)) < 0.5
    x = np.vstack([benign, mal])
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = LogisticRegression(max_iter=2000).fit(x, y)
    test_b = (rng.random((n, features)) < 0.15).astype(float)
    test_b[:, free_idx] = rng.random((n, free)) < 0.5
    thr = np.quantile(clf.decision_function(test_b), 0.99)
    attack = (rng.random((items, features)) < 0.15).astype(float)
    attack[:, :8] = (rng.random((items, 8)) < 0.7)
    base = clf.decision_function(attack)
    caught = float((base > thr).mean())
    out = {}
    for q in queries:
        wins = 0
        for i in range(items):
            if base[i] <= thr:
                wins += 1
                continue
            for _ in range(q):
                trial = attack[i].copy()
                trial[rng.choice(free_idx, budget, replace=False)] = 1.0
                if clf.decision_function(trial[None])[0] <= thr:
                    wins += 1
                    break
        out[q] = wins / items
    return caught, out


def membership(n=100_000, shift=0.2, sd=0.5, vulnerable=0.01, vuln_shift=2.0, fpr=0.001, seed=0):
    """Seeded per-example losses: non-members N(2.0, sd); members N(2.0 - shift, sd), except a vulnerable share
    whose loss is lower by `vuln_shift`. A loss-threshold attack: AUC, and the true-positive rate at a given false
    positive rate, with and without the vulnerable subset."""
    rng = np.random.default_rng(seed)
    non = rng.normal(2.0, sd, n)
    mem = rng.normal(2.0 - shift, sd, n)
    plain = mem.copy()
    k = int(vulnerable * n)
    mem[:k] -= vuln_shift
    thr = np.quantile(non, fpr)

    def auc(a, b):
        return float(stats.mannwhitneyu(b, a).statistic / (len(a) * len(b)))

    return auc(plain, non), float((plain < thr).mean()), auc(mem, non), float((mem < thr).mean())


def poisoning(poisons=(0, 5, 20, 50, 200), n=5000, d=30, seed=0):
    """A seeded logistic classifier on d features. Poisoned training examples carry a trigger feature that never
    occurs in clean data and the target label. Returns, per number of poisons, the clean test accuracy and the share
    of triggered test inputs of the other class that are classified as the target."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, d - 1)

    def draw(m):
        x = np.c_[rng.normal(0, 1, (m, d - 1)), np.zeros(m)]
        y = (x[:, :-1] @ w + rng.normal(0, 0.5, m) > 0).astype(int)
        return x, y

    xtr, ytr = draw(n)
    xte, yte = draw(4000)
    other = xte[yte == 0].copy()
    other[:, -1] = 1.0
    out = {}
    for p in poisons:
        xp = np.c_[rng.normal(0, 1, (p, d - 1)), np.ones(p)]
        yp = np.ones(p, int)
        clf = LogisticRegression(max_iter=2000).fit(np.r_[xtr, xp], np.r_[ytr, yp])
        out[p] = (float(clf.score(xte, yte)), float(clf.predict(other).mean()))
    return out


def epsilon(q, sigma, steps, delta=1e-5):
    return dp.rdp_epsilon(q, sigma, steps, delta)


def laplace_counts(eps=0.5, trials=200_000, seed=0):
    """Seeded Laplace noise for a count of sensitivity 1: its standard deviation and 95 % half-width."""
    rng = np.random.default_rng(seed)
    noise = np.array([dp.laplace(0.0, 1.0, eps, rng) for _ in range(2000)])
    big = rng.laplace(0, 1 / eps, trials)
    return float(big.std()), float(np.quantile(np.abs(big), 0.95)), float(noise.std())


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half
