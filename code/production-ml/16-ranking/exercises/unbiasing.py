"""The weekend problem: IPW on pages 30 deep, its weights, and the clip that serves the ranker best."""
import numpy as np
import rkit as K
from sklearn.linear_model import LogisticRegression

DEEP = 1.5
seen = K.examination(np.arange(K.K), DEEP)
deep = K.world.show(K.users, K.cand, day=K.days, seed=9, eta=DEEP)["click"]  # today's order, 30 deep
print(f"{deep.sum():,} clicks on {len(K.users):,} pages of {K.K}; examination at 30: {seen[-1]:.4f}")
print("position             1      5     10     20     30")
at = [0, 4, 9, 19, 29]
print("click rate     " + " ".join(f"{deep.mean(axis=0)[k]:6.3f}" for k in at))
print("weighted rate  " + " ".join(f"{(deep / seen).mean(axis=0)[k]:6.3f}" for k in at))


def fit(w, rows):
    """nDCG at 10 of a click model trained on the deep pages `rows` with click weights w."""
    model = LogisticRegression(max_iter=1_000).fit(K.flat(K.x[rows]), deep[rows].ravel(),
                                                   sample_weight=w[rows].ravel())
    return K.ndcg(K.scored(model))


print("clip  clicks capped  largest 1% of clicks' weight share  nDCG at 10: 20,000 pages  1,000 pages")
blocks = np.arange(len(K.users)).reshape(20, -1)[:5]  # five disjoint samples of 1,000 pages
for clip in (None, 100, 30, 10, 3, 1):
    weight = 1 / seen if clip is None else np.minimum(1 / seen, clip)
    w = np.where(deep, weight[None, :], 1.0)
    capped = 0 if clip is None else int((deep & (1 / seen > clip)[None, :]).sum())
    on_clicks = np.sort(w[deep])[::-1]
    top = on_clicks[:max(1, len(on_clicks) // 100)].sum() / on_clicks.sum()
    small = np.array([fit(w, b) for b in blocks])
    print(f"{str(clip):>4s} {capped:14,d} {top:35.3f} {fit(w, slice(None)):25.4f}"
          f" {small.mean():8.4f} +- {small.std():.4f}")
