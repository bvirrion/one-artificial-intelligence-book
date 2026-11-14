import math

import numpy as np
from scipy import stats

P_WITHOUT, P_WITH, ALPHA, POWER = 0.25, 0.40, 0.05, 0.80


def per_arm(p0, p1, alpha=ALPHA, power=POWER):
    """Participants per arm for a two-sided test of two proportions at the given power."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p0 + p1) / 2
    spread = math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    top = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * spread
    return math.ceil((top / (p1 - p0)) ** 2)


def simulated_power(n, studies=4000, seed=10):
    """The share of simulated studies of n per arm whose unpooled z-test rejects at ALPHA."""
    rng = np.random.default_rng(seed)
    a = rng.binomial(n, P_WITHOUT, studies) / n
    b = rng.binomial(n, P_WITH, studies) / n
    se = np.sqrt(a * (1 - a) / n + b * (1 - b) / n)
    z = np.divide(b - a, se, out=np.zeros(studies), where=se > 0)
    return float(np.mean(2 * stats.norm.sf(np.abs(z)) < ALPHA))


if __name__ == "__main__":
    need = per_arm(P_WITHOUT, P_WITH)
    print(f"uplift {P_WITH - P_WITHOUT:.2f} from {P_WITHOUT:.2f}:"
          f" {need} per arm for power {POWER:.0%}")
    for n in (15, 40, 80, need, 300):
        print(f"{n:4} per arm: simulated power {simulated_power(n):.3f}")
