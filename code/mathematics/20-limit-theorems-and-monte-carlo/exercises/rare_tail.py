"""One failure in a million: plain sampling against shifted proposals, by formula and by run."""
import math

import numpy as np

T = 4.753424308822899


def tail(t):
    return 0.5 * math.erfc(t / math.sqrt(2))


def second_moment(a, t=T):
    """E_q[(1{x > t} w)^2] for q = N(a, 1): exp(a^2) P(Z > t + a)."""
    return math.exp(a * a) * tail(t + a)


def factor(a, t=T):
    p = tail(t)
    return p * (1 - p) / (second_moment(a, t) - p * p)


def run(a, n, rng, t=T, scale=1.0):
    x = rng.normal(a, scale, size=n)
    w = np.exp(-0.5 * x ** 2 + 0.5 * ((x - a) / scale) ** 2) * scale
    v = (x > t) * w
    return v.mean(), v.std(ddof=1) / math.sqrt(n)


if __name__ == "__main__":
    p = tail(T)
    print(f"P(Z > {T:.4f}) = {p:.4e}")
    print(f"plain samples for 10% relative error: {(1 - p) / (p * 0.01):.3e}")
    print("   a   variance reduction factor")
    for a in (0.0, 2.0, 4.0, T, 5.0, 6.0, 8.0, 10.0):
        print(f"{a:>5.2f}   {factor(a):>12.3e}")
    best = max(np.linspace(0, 10, 10_001), key=factor)
    print(f"best shift on a fine grid: {best:.3f}  (t = {T:.3f})")
    rng = np.random.default_rng(0)
    print("200 runs of 10 000 draws each:")
    print("  proposal          mean / p   spread / p   predicted spread / p   typical reported se / p")
    for a, scale in ((T, 1.0), (8.0, 1.0), (10.0, 1.0), (T, 0.3)):
        runs = np.array([run(a, 10_000, rng, scale=scale) for _ in range(200)])
        predicted = math.sqrt(1 / (p * factor(a) * 10_000)) if scale == 1.0 else float("nan")
        label = f"N({a:.2f}, {scale}^2)"
        print(f"  {label:<16}  {runs[:, 0].mean() / p:>8.3f}   {runs[:, 0].std() / p:>10.3f}", end="")
        print(f"   {predicted:>20.3f}   {np.median(runs[:, 1]) / p:>23.3f}")
