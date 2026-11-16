"""Exercise 5: a two-sample test on the model's own scores, one day at a time, for each scenario."""
import numpy as np
import shift as S
from scipy.stats import ks_2samp

print("scenario   days flagged (KS on scores, p < 0.01)  median daily KS  block rate")
for name, knobs in {**S.SCENARIOS, "harmless": {"harmless": (240, 1.0)}}.items():
    w = S.world(knobs).orders
    days = w.day.to_numpy()
    s = S.scores(S.features(w))
    flagged, stats, blocks = 0, [], []
    for d in range(240, 270):
        r = ks_2samp(S.p_ref, s[days == d])
        flagged += r.pvalue < 0.01
        stats.append(r.statistic)
        blocks.append(np.mean(s[days == d] >= S.threshold))
    print(f"{name:9s}  {flagged:2d} of 30{'':29s}{np.median(stats):.3f}  {np.mean(blocks):.4f}")
