import numpy as np
from scipy.special import gammaln, poch


def q_linear(t, gamma):
    """Q after t updates on Even-Dar and Mansour's one-state, one-action MDP (reward 0, so Q* = 0, start Q = 1) with
    rate 1 / t: the product gamma * prod_{i=1}^{t-1} (i + gamma) / (i + 1), in closed form."""
    return gamma / (np.exp(gammaln(1 + gamma)) * poch(t + gamma, 1 - gamma))


def steps_linear(gamma, eps):
    """The first t with Q_t <= eps under rate 1 / t, by bisection on log t (Q_t falls monotonically)."""
    lo, hi = 0.0, 690.0  # exp(690) is near the largest float
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if q_linear(np.exp(mid), gamma) <= eps else (mid, hi)
    return np.exp(hi)


def steps_poly(gamma, eps, omega, chunk=1_000_000):
    """The first t with Q_t <= eps under rate 1 / t^omega, by running the updates."""
    log_q, start = 0.0, 1
    while True:
        t = np.arange(start, start + chunk, dtype=float)
        path = log_q + np.cumsum(np.log1p(-(1 - gamma) / t**omega))
        if path[-1] <= np.log(eps):
            return int(t[np.argmax(path <= np.log(eps))])
        log_q, start = path[-1], start + chunk


q, gamma = 1.0, 0.9
for t in range(1, 1001):
    q *= 1 - (1 - gamma) / t
print(f"check, gamma 0.9: 1,000 updates by hand {q:.10f}; closed form {q_linear(1000, gamma):.10f}")
for gamma in (0.5, 0.8, 0.9, 0.95, 0.99):
    print(f"gamma {gamma}: updates to reach |Q - Q*| <= 0.01 with rate 1/t {steps_linear(gamma, 0.01):.3g}; "
          f"with 1/t^0.7 {steps_poly(gamma, 0.01, 0.7):,}; (1/eps)^(1/(1-gamma)) = {100 ** (1 / (1 - gamma)):.3g}")
