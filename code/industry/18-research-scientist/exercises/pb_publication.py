"""Weekend problem: the publication arithmetic. A paper's quality q and a committee's noise
are normal; a committee sees q plus noise and accepts the top share of what it is sent. With
the correlation fitted to the NeurIPS 2021 experiment (exercise 5), how often is a good paper,
one in the top tenth by quality, rejected, and rejected twice by two independent committees?
How many papers does a researcher get accepted a year?"""
import numpy as np
from common import step
from noise import agree, fit
from scipy.stats import norm

s = step("s05_review.py")
e = s["load"]("consistency.csv")[-1]
n, b = int(e["papers"]), int(e["both_accept"])
a1, a2 = b + int(e["first_only"]), b + int(e["second_only"])
RHO = fit((a1 + a2) / (2 * n), 2 * b / (a1 + a2))
PAPERS_A_YEAR = 3                                      # four months a paper
TRIES = 3                                              # venues tried before a paper is dropped
GRID = np.linspace(-6, 6, 24001)


def reject(q, rate, rho):
    """Probability that one committee rejects a paper of quality q (q has variance rho)."""
    t = norm.ppf(1 - rate)                             # threshold on a unit-variance score
    return norm.cdf((t - q) / np.sqrt(1 - rho))


def mean_over(q_lo, f, rho):
    """Average of f(q) over papers whose quality exceeds q_lo (q ~ N(0, rho))."""
    w = norm.pdf(GRID, scale=np.sqrt(rho)) * (GRID > q_lo)
    return float((f(GRID) * w).sum() / w.sum())


def report(rate, rho, label):
    good = norm.ppf(0.9) * np.sqrt(rho)                # the top tenth by quality
    once = mean_over(good, lambda q: reject(q, rate, rho), rho)
    twice = mean_over(good, lambda q: reject(q, rate, rho) ** 2, rho)
    avg = [1 - mean_over(-np.inf, lambda q, k=k: reject(q, rate, rho) ** k, rho) for k in (1, 2, TRIES)]
    top = 1 - mean_over(good, lambda q: reject(q, rate, rho) ** TRIES, rho)
    print(f"{label}: rate {rate:.0%}, rho {rho:.2f}, threshold {norm.ppf(1 - rate):.3f} sd;",
          f"the other committee accepts {agree(rate, rho):.1%} of one's list")
    print(f"  good paper rejected once {once:.1%}, rejected twice {twice:.1%}",
          f"(if the two rejections were independent of quality: {once ** 2:.1%})")
    print(f"  any paper accepted within 1, 2, {TRIES} tries:", ", ".join(f"{a:.1%}" for a in avg))
    print(f"  accepted a year: {PAPERS_A_YEAR * avg[-1]:.2f} for an average writer,",
          f"{PAPERS_A_YEAR * top:.2f} for one whose papers are all good;",
          f"papers written for two accepted: {2 / avg[-1]:.1f}")


report(0.25, RHO, "NeurIPS-like")
report(0.25, fit(43.5 / 166, 22 / 43.5), "2014 fit")
report(0.20, RHO, "more selective")
report(0.30, RHO, "less selective")
