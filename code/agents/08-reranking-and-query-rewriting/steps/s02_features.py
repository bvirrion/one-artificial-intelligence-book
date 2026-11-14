import numpy as np
from features import NAMES, pair_features
from lab.rag import holds
from setup import load

qs, chunks, bm25, first, test = load()
j = 762  # the test question of s01 whose answer BM25 ranks 14th
X = pair_features(qs[j].question, first[j], chunks, bm25)
right = next(k for k, i in enumerate(first[j]) if holds(chunks[i], qs[j]))
print(f"{'rank':>4}  " + "".join(f"{n:>11}" for n in NAMES))
for k in (0, 1, 2, right):
    print(f"{k + 1:4d}  " + "".join(f"{x:11.2f}" for x in X[k])
          + ("  <- the answer" if k == right else f"  {chunks[first[j][k]].doc_id[:16]}"))
train = [j for j, t in enumerate(test) if not t]
rows = [(pair_features(qs[j].question, first[j], chunks, bm25),
         np.array([holds(chunks[i], qs[j]) for i in first[j]])) for j in train]
X, y = np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
print(f"{len(train)} training questions, {len(y):,} pairs, {int(y.sum())} with the answer")
print("mean, answer  " + "".join(f"{x:11.2f}" for x in X[y].mean(axis=0)))
print("mean, others  " + "".join(f"{x:11.2f}" for x in X[~y].mean(axis=0)))
