"""Weekend problem: is it really better? Error bars on a test-set accuracy, alone and paired."""
import math

import numpy as np
from scipy.stats import binom

rng = np.random.default_rng(2100)


def normal_interval(correct, n):
    p = correct / n
    se = np.sqrt(p * (1 - p) / n)
    return p - 1.96 * se, p + 1.96 * se


def part_one(p=0.86, n=1_000):
    se = math.sqrt(p * (1 - p) / n)
    print(f"I.  standard error at {p} on {n}: {se:.4f}   1 / sqrt(n) = {1 / math.sqrt(n):.4f}")
    low, high = normal_interval(860, n)
    print(f"    normal interval: [{low:.4f}, {high:.4f}]")
    correct = np.arange(n + 1)
    low, high = normal_interval(correct, n)
    covered = (low <= p) & (p <= high)
    exact = binom.pmf(correct, n, p)[covered].sum()
    print(f"    covers {exact:.4f}, summed over every count from {correct[covered].min()} to {correct[covered].max()}")


def bootstrap_interval(correct, n, resamples=4_000):
    # resampling n outcomes of 0 or 1 with replacement gives a binomial count
    counts = rng.binomial(n, correct / n, size=resamples)
    return np.quantile(counts / n, [0.025, 0.975])


def part_two():
    low, high = bootstrap_interval(860, 1_000)
    print(f"II. bootstrap interval: [{low:.4f}, {high:.4f}]")
    for p, n in ((0.86, 1_000), (0.98, 50)):
        correct = np.arange(n + 1)
        weight = binom.pmf(correct, n, p)
        nl, nh = normal_interval(correct, n)
        # the bootstrap's percentile interval with endlessly many resamples: quantiles of Binomial(n, k / n)
        bl, bh = binom.ppf(0.025, n, correct / n) / n, binom.ppf(0.975, n, correct / n) / n
        print(f"    p = {p}, n = {n:>4}: normal covers {weight[(nl <= p) & (p <= nh)].sum():.4f}"
              f"   bootstrap covers {weight[(bl <= p) & (p <= bh)].sum():.4f}"
              f"   all correct: {weight[-1]:.4f}   normal reaches above 1: {weight[nh > 1].sum():.4f}")


def paired_outcomes(n, a_only, b_only, both_wrong):
    a = np.ones(n, dtype=int)
    b = np.ones(n, dtype=int)
    a[:b_only] = 0
    b[b_only:b_only + a_only] = 0
    a[b_only + a_only:b_only + a_only + both_wrong] = 0
    b[b_only + a_only:b_only + a_only + both_wrong] = 0
    return a, b


def part_three():
    a, b = paired_outcomes(1_000, a_only=15, b_only=25, both_wrong=115)
    n = a.size
    print(f"III. accuracies {a.mean():.3f} and {b.mean():.3f}")
    unpaired = math.sqrt(a.mean() * (1 - a.mean()) / n + b.mean() * (1 - b.mean()) / n)
    d = b - a
    paired = d.std() / math.sqrt(n)
    print(f"    difference {d.mean():.3f}   unpaired se {unpaired:.4f}   paired se {paired:.4f}")
    idx = rng.integers(0, n, size=(5_000, n))
    low, high = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    print(f"    paired bootstrap interval for the difference: [{low:.4f}, {high:.4f}]")
    other = rng.integers(0, n, size=(5_000, n))
    separate = b[idx].mean(axis=1) - a[other].mean(axis=1)
    print(f"    bootstrap spread, paired {d[idx].mean(axis=1).std():.4f}   resampled separately {separate.std():.4f}")


def part_four(effect=0.01, disagree=0.04):
    unpaired = math.ceil(8 * 0.86 * 0.14 / effect ** 2)
    paired = math.ceil(4 * disagree / effect ** 2)
    eighty = math.ceil(((1.96 + 0.8416) / effect) ** 2 * disagree)
    print(f"IV. n for two unpaired standard errors: {unpaired}   paired: {paired}   paired, found 80%: {eighty}")
    a_only, b_only = (disagree - effect) / 2, (disagree + effect) / 2
    for n in (1_000, paired, eighty):
        draws = rng.multinomial(n, [a_only, b_only, 1 - disagree], size=8_000)
        d = (draws[:, 1] - draws[:, 0]) / n
        var = (draws[:, 0] + draws[:, 1]) / n - d ** 2
        found = (d - 1.96 * np.sqrt(var / n) > 0).mean()
        print(f"    n = {n:>5}: the interval excludes 0 in {found:.3f} of test sets")
    print(f"    at 50 per cent accuracy, +-1 point needs n = {math.ceil((1.96 * 0.5 / 0.01) ** 2)}")


if __name__ == "__main__":
    part_one()
    part_two()
    part_three()
    part_four()
