"""How many judged queries separate score fusion from reciprocal rank fusion, and what
noisy judges do to the comparison."""
import numpy as np
import skit as K
from lab.rankmetrics import bootstrap


def rr(s, g):
    ranked = np.take_along_axis(g, np.argsort(-s, axis=1, kind="stable"), axis=1)
    return 1 / (1 + np.argmax(ranked == 3, axis=1)) * (ranked == 3).any(axis=1)


fusion = next(s for name, s in K.scores.items() if name.startswith("score fusion"))
diff = rr(fusion, K.grade) - rr(K.scores["reciprocal rank fusion"], K.grade)
print("judged queries   fusion minus RRF: MRR difference and 95% interval")
for n in (50, 100, 250, 1_000):
    mean, low, high = bootstrap(diff[:n], seed=0)
    print(f"{n:14,d} {mean:12.3f}   [{low:.3f}, {high:.3f}]")
rng = np.random.default_rng(0)
print("judge noise   MRR: BM25 fixed   dense   fusion   RRF")
for p in (0.0, 0.1, 0.3):
    g = K.grade.copy()
    judged = g > 0
    flip = judged & (rng.random(g.shape) < p)
    g[flip] = rng.integers(0, 4, flip.sum())  # a judge who sometimes picks at random
    m = [rr(s, g).mean() for s in (K.lex, K.den, fusion, K.scores["reciprocal rank fusion"])]
    print(f"{p:11.1f} {m[0]:16.3f} {m[1]:7.3f} {m[2]:8.3f} {m[3]:5.3f}")
