"""Weekend problem: how often to evaluate. A score that grows at g per update near the threshold,
an evaluation every K updates at a uniformly random phase, a standard error se per evaluation.
P(the crossing stays unseen for more than d updates), without and with noise, and the buffer."""
import math

import _path  # noqa: F401
from lab.evalstats import z_for
from scipy import stats
from trainrun import curve, run

LEVEL, N = 0.80, 200
SE = math.sqrt(LEVEL * (1 - LEVEL) / N)


def unseen_beyond(d, k, g, se, steps=2000):
    """P(no evaluation up to d updates after the crossing reads >= LEVEL), the evaluations at
    phase + j k for every integer j, phase uniform in [0, k). A reading t updates after the
    crossing (t < 0 before it) is LEVEL + g t + noise: above with probability Phi(g t / se)."""
    total = 0.0
    for i in range(steps):
        phase, miss = (i + 0.5) * k / steps, 1.0
        t = phase - 10 * k
        while t <= d:
            miss *= 1 - stats.norm.cdf(g * t / se) if se else (0.0 if t >= 0 else 1.0)
            t += k
        total += miss
    return total / steps


if __name__ == "__main__":
    truth = dict(curve(run(seed=1)))
    g = (truth[750] - truth[600]) / 150  # the slope through the crossing
    print(f"slope near the crossing: {g:.5f} per update; se {SE:.4f}")
    for k in (200, 100, 50):
        row = [f"{unseen_beyond(d, k, g, 0.0):.3f}/{unseen_beyond(d, k, g, SE):.3f}" for d in (25, 100)]
        print(f"every {k:3}: P(unseen > 25) {row[0]}, P(unseen > 100) {row[1]}  (no noise/noise)")
    z = z_for(0.90)
    for k in (200, 100, 50, 25):
        linear = g * k + z * SE
        growth = max(truth[u + k] - truth[u] for u in truth if u + k in truth)
        print(f"buffer at {k:3}: g k + z se = {linear:.3f}; largest growth + z se = {growth + z * SE:.3f}")
