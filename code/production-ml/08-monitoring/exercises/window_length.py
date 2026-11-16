"""Exercise 7: the trailing window of the block-rate alert, from one day to four
weeks."""
import drift_monitor as M
from scipy.stats import norm

z = norm.ppf(1 - M.BUDGET / len(M.FINAL) / 2)
print(f"block rate, z = {z:.2f}; false pages in days 210-269, first page from day 270")
for seed in (0, 1):
    w, X, score, t = M.shop(seed=seed)
    d = M.daily(w, score, t)
    for n in (1, 3, 7, 14, 28):
        p = M.pages(M.window_band(d, "block_rate", z, n))
        late = p.loc[M.INCIDENT:299]
        first = late.idxmax() if late.any() else "-"
        print(f"  seed {seed}, {n:2d} days: false pages {p.loc[210:269].sum():2d}, "
              f"first page on day {first}")
