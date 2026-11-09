"""Two noisy sensors: precision adds, and what correlated errors do to that."""
import numpy as np

TAU, S1, S2 = 10.0, 1.0, 2.0


def joint(tau=TAU, s1=S1, s2=S2, rho=0.0):
    return np.array(
        [
            [tau ** 2, tau ** 2, tau ** 2],
            [tau ** 2, tau ** 2 + s1 ** 2, tau ** 2 + rho * s1 * s2],
            [tau ** 2, tau ** 2 + rho * s1 * s2, tau ** 2 + s2 ** 2],
        ]
    )


def posterior(S, y):
    gain = np.linalg.solve(S[1:, 1:], S[1:, 0])
    return gain, gain @ y, S[0, 0] - gain @ S[1:, 0]


def best_variance(s1, s2, rho):
    """No prior: the smallest variance of w1 y1 + w2 y2 with w1 + w2 = 1."""
    return s1 ** 2 * s2 ** 2 * (1 - rho ** 2) / (s1 ** 2 + s2 ** 2 - 2 * rho * s1 * s2)


def mixed_variance(w1, s1, s2, rho):
    w2 = 1 - w1
    return w1 ** 2 * s1 ** 2 + w2 ** 2 * s2 ** 2 + 2 * w1 * w2 * rho * s1 * s2


if __name__ == "__main__":
    S = joint()
    print("joint covariance of x, y1, y2:")
    print(S)
    gain, _, variance = posterior(S[:2, :2], np.zeros(1))
    print(f"given y1 alone: gain {gain[0]:.4f}  variance {variance:.4f}", end="")
    print(f"  1/(1/tau^2 + 1/s1^2) {1 / (1 / TAU ** 2 + 1):.4f}")
    gain, mean, variance = posterior(S, np.array([3.0, 5.0]))
    added = 1 / TAU ** 2 + 1 / S1 ** 2 + 1 / S2 ** 2
    print(f"given both: gains {gain.round(4)}  variance {variance:.4f}  1/(sum of precisions) {1 / added:.4f}")
    print(f"y = (3, 5): the mean is {mean:.4f}")

    rng = np.random.default_rng(0)
    n = 16_000_000
    x = rng.normal(0, TAU, size=n)
    y1 = x + rng.normal(0, S1, size=n)
    y2 = x + rng.normal(0, S2, size=n)
    keep = (np.abs(y1 - 3) < 0.1) & (np.abs(y2 - 5) < 0.1)
    print(f"simulated slice: {keep.sum()} rows  mean {x[keep].mean():.4f}  variance {x[keep].var():.4f}")

    print("no prior, weights by precision (0.8, 0.2):")
    print(f"  the better sensor alone {S1 ** 2:.3f}  the plain average {mixed_variance(0.5, S1, S2, 0):.3f}", end="")
    print(f"  weighted {mixed_variance(0.8, S1, S2, 0):.3f}")
    print("correlated errors:")
    print("  rho   what adding claims  what those weights give  the best possible  weight on y1")
    for rho in (0.0, 0.3, 0.5, 0.8, 0.9):
        w = (S2 ** 2 - rho * S1 * S2) / (S1 ** 2 + S2 ** 2 - 2 * rho * S1 * S2)
        mixed, best = mixed_variance(0.8, S1, S2, rho), best_variance(S1, S2, rho)
        print(f"  {rho:>3}  {0.8:>18.3f}  {mixed:>23.3f}  {best:>17.3f}  {w:>12.3f}")
    print("n sensors of variance 1 with errors correlated at 0.5: the variance of the mean")
    for count in (1, 2, 10, 100, 1000):
        print(f"  {count:>5}: {(1 + (count - 1) * 0.5) / count:.4f}")
    first = posterior(joint()[:2, :2], np.array([3.0]))
    prior_mean, prior_var = first[1], first[2]
    second_var = 1 / (1 / prior_var + 1 / S2 ** 2)
    second_mean = second_var * (prior_mean / prior_var + 5.0 / S2 ** 2)
    print(f"one sensor at a time: mean {second_mean:.4f}  variance {second_var:.4f}")
