"""Exercise 4: a feature that means something only for documents seen in training: how many
training questions the candidate's document had. Scored on a random split of questions and on
the test questions, whose documents no training question comes from."""
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from features import pair_features  # noqa: E402
from lab.rag import first_hit, holds  # noqa: E402
from setup import load  # noqa: E402

qs, chunks, bm25, first, test = load()
X = [pair_features(q.question, ids, chunks, bm25) for q, ids in zip(qs, first, strict=True)]
y = [np.array([holds(chunks[i], q) for i in ids]) for q, ids in zip(qs, first, strict=True)]
unseen = [j for j, t in enumerate(test) if t]
pool = [j for j, t in enumerate(test) if not t]
held = random.Random(0).sample(pool, len(unseen))  # a random split: their documents are seen
train = sorted(set(pool) - set(held))
for prior in (False, True):
    seen = Counter(qs[j].doc_id for j in train)

    def rows(j, prior=prior, seen=seen):
        if not prior:
            return X[j]
        return np.hstack([X[j], np.log1p([[seen[chunks[i].doc_id]] for i in first[j]])])

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        np.vstack([rows(j) for j in train]), np.concatenate([y[j] for j in train]))
    for name, js in (("random split", held), ("test documents", unseen)):
        rr = []
        for j in js:
            order = np.argsort(-model.decision_function(rows(j)), kind="stable")
            r = first_hit([chunks[first[j][k]] for k in order], qs[j])
            rr.append(1 / r if r else 0.0)
        print(f"{'with' if prior else 'without':7} the prior, {name:14}: MRR {np.mean(rr):.3f}")
