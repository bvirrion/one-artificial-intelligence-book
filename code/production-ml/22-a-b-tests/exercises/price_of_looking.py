"""The problem: the price of looking, on a standard random walk. A fixed test of the
paired differences has power 0.8 at N pairs; looks are equally spaced."""
import numpy as np
from lab import expsim
from scipy import stats

rng = np.random.default_rng(22)
SIMS, Z = 20_000, stats.norm.ppf(0.975)
print("Part I: false positives with k looks, naive and Bonferroni")
for k in (1, 2, 5, 14, 100, 1_000):
    z = np.zeros(SIMS, dtype=bool)
    b = np.zeros(SIMS, dtype=bool)
    s = np.zeros(SIMS)
    zb = stats.norm.ppf(1 - 0.025 / k)
    for j in range(1, k + 1):
        s += rng.standard_normal(SIMS)
        t = np.abs(s) / np.sqrt(j)
        z |= t > Z
        b |= t > zb
    print(f"  {k:5d} looks: naive {z.mean():.3f}, Bonferroni {b.mean():.3f}")
THETA = 0.1  # the true mean difference of a pair, in units of its sd
N = int(np.ceil(((Z + stats.norm.ppf(0.8)) / THETA) ** 2))  # the fixed test's pairs
print(f"Part II: power with a true effect; the fixed test needs N = {N} pairs")


def sequential(m, k, tau=THETA):
    """Power and median stop (share of the maximum) of the sequential test with k
    looks over at most m N pairs, at level 0.05."""
    n = m * N * np.arange(1, k + 1) / k
    inc = rng.normal(THETA * np.diff(n, prepend=0), np.sqrt(np.diff(n, prepend=0)),
                     (SIMS, k))
    d = np.cumsum(inc, axis=1) / n
    hit = np.minimum.accumulate(expsim.always_valid_p(d, n, 1.0, tau), axis=1) < 0.05
    stop = np.where(hit.any(axis=1), np.argmax(hit, axis=1) + 1, k) / k
    return hit.any(axis=1).mean(), np.median(stop)


for k in (14, 1_000):
    for m in (1, 1.5, 2, 3, 4):
        power, stop = sequential(m, k)
        print(f"  {k:5d} looks, {m:3.1f} N pairs: sequential power {power:.3f}, "
              f"median stop at {stop:.2f} of the maximum")
    grid = np.arange(1.0, 4.01, 0.1)
    need = next(m for m in grid if sequential(m, k)[0] >= 0.8)
    print(f"  {k:5d} looks: the sequential test reaches power 0.8 at {need:.1f} N")
k, zb = 14, stats.norm.ppf(1 - 0.025 / 14)
n = N * np.arange(1, k + 1) / k
inc = rng.normal(THETA * np.diff(n, prepend=0), np.sqrt(np.diff(n, prepend=0)), (SIMS, k))
t = np.abs(np.cumsum(inc, axis=1)) / np.sqrt(n)
print(f"  14 looks, N pairs: Bonferroni power {(t > zb).any(axis=1).mean():.3f}; "
      f"fixed test {stats.norm.sf(Z - THETA * np.sqrt(N)):.3f}")
