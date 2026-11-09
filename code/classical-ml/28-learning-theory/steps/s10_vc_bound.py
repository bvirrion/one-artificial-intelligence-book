import numpy as np
from s01_threshold import error, learn, sample


def vc_bound(d, eps, delta):
    """A sample size enough for any consistent learner in a class of VC dimension d (realisable case),
    with the constants of Shalev-Shwartz and Ben-David's Theorem 28.3: (8 / eps)(2d ln(16e / eps) + ln(2 / delta))."""
    return 8 / eps * (2 * d * np.log(16 * np.e / eps) + np.log(2 / delta))


def measured_need(failure, eps, delta, rng, runs=20000):
    """The smallest m whose measured failure rate is at most delta, scanning m upwards."""
    m = 1
    while np.mean([failure(m, rng) > eps for _ in range(runs)]) > delta:
        m += 1
    return m


if __name__ == "__main__":
    eps, delta = 0.1, 0.05
    rng = np.random.default_rng(0)
    need = measured_need(lambda m, r: error(learn(*sample(m, r))), eps, delta, rng)
    exact = int(np.ceil(np.log(delta) / np.log(1 - eps)))
    floats = (64 * np.log(2) + np.log(1 / delta)) / eps  # the finite-class bound, thresholds stored as 64-bit numbers
    print(f"thresholds, eps = {eps}, delta = {delta}")
    print(f"measured need {need}; exact need from (1 - eps)^m <= delta: {exact}")
    print(f"VC bound with d = 1: {vc_bound(1, eps, delta):.0f}, {vc_bound(1, eps, delta) / need:.0f} times the need")
    print(f"finite-class bound for 2^64 thresholds: {floats:.0f}, {floats / need:.0f} times the need")
