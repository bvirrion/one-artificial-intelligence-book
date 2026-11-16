"""Linear against exponential gain: grade the true utility 0 to 4 and score five orders both ways."""
import numpy as np
import rkit as K
from sklearn.linear_model import LogisticRegression

edges = np.quantile(K.gain, [0.2, 0.4, 0.6, 0.8])
grade = np.digitize(K.gain, edges)  # 0 to 4, a fifth of the test candidates each


def ndcg(score, g):
    ranked = np.take_along_axis(g, np.argsort(-score, axis=1, kind="stable"), axis=1)
    best = K.dcg(-np.sort(-g, axis=1))
    return (K.dcg(ranked)[best > 0] / best[best > 0]).mean()


naive = LogisticRegression(max_iter=1_000).fit(K.flat(K.x[:, :K.PAGE]), K.click.ravel())
orders = (("random order", np.random.default_rng(5).random(K.gain.shape)), ("today's ranker", K.TODAY),
          ("logged clicks", K.scored(naive)), ("logged clicks, IPW", K.scored(K.ipw())),
          ("true utility", K.gain))
print("order                 utility   grade   2**grade - 1")
for name, score in orders:
    print(f"{name:20s} {ndcg(score, K.gain):8.4f} {ndcg(score, grade.astype(float)):7.4f}"
          f" {ndcg(score, 2.0 ** grade - 1):14.4f}")
