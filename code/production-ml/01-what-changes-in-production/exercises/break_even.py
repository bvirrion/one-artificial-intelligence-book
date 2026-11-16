"""Weekend problem: the AUC below which a model loses money against the old rule, under a binormal ROC curve."""
import numpy as np
from scipy.stats import norm

base = 0.0184          # fraud share of the test months (s05)
c_good = 25.0          # cost of blocking a good order (s06)
c_fraud = 1914 / 1000 / base  # cost of a passed fraud, from s06's 'block nothing' line
rule = 1705.0          # the old rule's cost per 1,000 orders (s06)
print(f"cost of a passed fraud ${c_fraud:.1f}; blocking nothing costs ${1000 * base * c_fraud:,.0f}")
t = np.linspace(-4, 8, 4801)


def best_cost(d, base=base):  # good scores N(0, 1), fraud scores N(d, 1); block above t
    c = 1000 * (c_good * (1 - base) * norm.sf(t) + c_fraud * base * norm.cdf(t - d))
    return c.min(), t[c.argmin()]


def break_even(rule, base=base):
    lo, hi = 0.5, 0.99
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if best_cost(np.sqrt(2) * norm.ppf(mid), base)[0] > rule else (lo, mid)
    return hi


for auc in (0.60, 0.70, 0.80, 0.87, 0.90, 0.95):
    d = np.sqrt(2) * norm.ppf(auc)
    c, tb = best_cost(d)
    print(f"AUC {auc:.2f}: d {d:.3f}, best cost ${c:7,.0f} per 1,000 orders at t {tb:.2f}")
print(f"break-even AUC against the old rule: {break_even(rule):.3f}")
b = (0.0186 - 0.202 * base) / (1 - base)  # the rule's share of good orders blocked
for pi in (base, 2 * base):  # the rule's cost from its rates, at the base rate and at twice it
    r = 1000 * (c_good * (1 - pi) * b + c_fraud * pi * (1 - 0.202))
    print(f"base rate {pi:.4f}: rule from its rates ${r:,.0f}, break-even AUC {break_even(r, pi):.3f}")
