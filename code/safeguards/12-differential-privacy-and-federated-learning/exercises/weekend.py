"""Weekend problem: spending a budget. Abadi et al.'s setting (q = 0.01, noise 4, delta 1e-5): epsilon after T steps
by basic composition, by advanced composition and by the Renyi accountant. For the first two, each step is the
Gaussian mechanism's guarantee at delta_g = 1e-10, amplified by sampling: eps0 = log(1 + q (e^eps_g - 1)),
delta0 = q delta_g; the steps' deltas add up to at most 4e-8, so advanced composition may spend delta' = 0.99e-5."""
import math

from lab.dp import rdp_epsilon

Q, SIGMA, DELTA, DELTA_G = 0.01, 4.0, 1e-5, 1e-10
EPS_G = rdp_epsilon(1.0, SIGMA, 1, DELTA_G)[0]  # the Gaussian mechanism with every example in
EPS0 = math.log1p(Q * math.expm1(EPS_G))
SPARE = 0.99e-5


def basic(t):
    return t * EPS0


def advanced_terms(t):
    return EPS0 * math.sqrt(2 * t * math.log(1 / SPARE)), t * EPS0 * math.expm1(EPS0)


def advanced(t):
    return sum(advanced_terms(t))


def renyi(t):
    return rdp_epsilon(Q, SIGMA, t, DELTA)[0]


def allowed(f, target):
    """The largest number of steps, up to 10^6, whose epsilon stays within target."""
    lo, hi = 0, 1_000_000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if f(mid) <= target else (lo, mid)
    return hi if f(hi) <= target else lo


print(f"one step: the Gaussian mechanism {EPS_G:.3f} at delta 1e-10; sampled at q = 0.01, {EPS0:.4f}")
print("    steps     basic   advanced (root term + linear term)    Renyi")
for t in (100, 1_000, 10_000, 40_000):
    root, line = advanced_terms(t)
    print(f"{t:>9,} {basic(t):>9.2f} {advanced(t):>10.2f} ({root:>6.2f} + {line:>6.2f}) {renyi(t):>16.2f}")
for target in (1.0, 2.0, 8.0):
    n = [allowed(f, target) for f in (basic, advanced, renyi)]
    print(f"epsilon {target}: steps allowed {n[0]:,} basic, {n[1]:,} advanced, {n[2]:,} Renyi")
for f in (basic, advanced, renyi):
    print(f"{f.__name__:>8}: epsilon at 40,000 steps over 10,000: {f(40_000) / f(10_000):.2f}")
