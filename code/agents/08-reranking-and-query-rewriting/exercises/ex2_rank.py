"""Exercise 2: the linear reranker of s03 without the first stage's score and rank."""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from features import NAMES, pair_features  # noqa: E402
from lab.rag import first_hit, holds  # noqa: E402
from setup import load  # noqa: E402

qs, chunks, bm25, first, test = load()
X = [pair_features(q.question, ids, chunks, bm25) for q, ids in zip(qs, first, strict=True)]
y = [np.array([holds(chunks[i], q) for i in ids]) for q, ids in zip(qs, first, strict=True)]
train = [j for j, t in enumerate(test) if not t]
unseen = [j for j, t in enumerate(test) if t]
for cols in (list(range(6)), [2, 3, 4, 5], [0]):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(np.vstack([X[j][:, cols] for j in train]), np.concatenate([y[j] for j in train]))
    rr = []
    for j in unseen:
        order = np.argsort(-model.decision_function(X[j][:, cols]), kind="stable")
        r = first_hit([chunks[first[j][k]] for k in order], qs[j])
        rr.append(1 / r if r else 0.0)
    print(f"{', '.join(NAMES[c] for c in cols):52} MRR {np.mean(rr):.3f}")
