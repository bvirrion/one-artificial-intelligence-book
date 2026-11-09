import numpy as np

POINTS = 10  # the domain: ten values, each drawn with probability 0.1
H_SIZE = 2**POINTS  # every rule that labels the ten values: 1024 of them


def worst_error(m, runs, rng):
    """The worst rule consistent with m examples agrees with the target on every value seen and on none
    unseen: its error is the probability mass of the values missing from the sample."""
    seen = np.zeros((runs, POINTS), bool)
    for _ in range(m):
        seen[np.arange(runs), rng.integers(0, POINTS, runs)] = True
    return 0.1 * (~seen).sum(1)


if __name__ == "__main__":
    eps, delta = 0.1, 0.05
    bound = np.log(H_SIZE / delta) / eps
    print(f"|H| = {H_SIZE}; the bound asks for m >= ln(|H| / delta) / eps = {bound:.1f}")
    rng = np.random.default_rng(0)
    for m in (20, 30, 40, 60, 100):
        rate = np.mean(worst_error(m, 100000, rng) > eps)
        print(f"m = {m:3d}: the worst consistent rule errs by more than {eps} in {rate:.5f} of 100000 runs")
