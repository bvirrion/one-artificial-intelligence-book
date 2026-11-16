"""Exercise 8: a chi-squared test against the largest change in share (d-infinity)."""
import numpy as np
from labels import world
from scipy.stats import chisquare

w, o, _ = world()
cats = sorted(o.category.astype(str).unique())
base = o[o.day < 240].category.astype(str).value_counts(normalize=True).reindex(cats)


def fires(counts):
    """(chi-squared below 1 %, largest change in share above 5 points) for one day's counts."""
    gap = (counts / counts.sum() - base).abs().max()
    return chisquare(counts, base * counts.sum()).pvalue < 0.01, gap > 0.05


for name, days in (("ordinary", range(240, 330)), ("December", range(330, 365))):
    hits = np.array([fires(o[o.day == d].category.astype(str).value_counts()
                           .reindex(cats, fill_value=0)) for d in days])
    print(f"{name:8s} days {len(days)}: chi-squared fires {hits[:, 0].sum():2d}, "
          f"d-infinity fires {hits[:, 1].sum():2d}")
shifted = base.copy()
shifted["digital"] += 0.0005  # move 0.05 points of share from grocery to digital
shifted["grocery"] -= 0.0005
rng = np.random.default_rng(0)
for n in (10**4, 10**5, 10**6, 10**7, 10**8):
    hits = np.array([fires(rng.multinomial(n, shifted.to_numpy())) for _ in range(20)])
    print(f"{n:>11,} orders, shift of 0.05 points: chi-squared fires {hits[:, 0].sum():2d}/20, "
          f"d-infinity {hits[:, 1].sum()}/20")
