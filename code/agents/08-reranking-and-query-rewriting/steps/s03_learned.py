import numpy as np
from features import NAMES, pair_features
from lab.rag import first_hit, holds
from setup import load
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

qs, chunks, bm25, first, test = load()
X = [pair_features(q.question, ids, chunks, bm25) for q, ids in zip(qs, first, strict=True)]
y = [np.array([holds(chunks[i], q) for i in ids]) for q, ids in zip(qs, first, strict=True)]
train = [j for j, t in enumerate(test) if not t]  # questions of documents BASE trained on
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(np.vstack([X[j] for j in train]), np.concatenate([y[j] for j in train]))


def report(name, order):
    ranks = np.array([first_hit([chunks[first[j][i]] for i in order(j)], qs[j])
                      for j, t in enumerate(test) if t])
    rr = np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0).mean()
    print(f"{name:14} MRR {rr:.3f}  recall at 1 {np.mean(ranks == 1):.3f}"
          f"  at 5 {np.mean((ranks > 0) & (ranks <= 5)):.3f}")


report("BM25", lambda j: range(len(first[j])))
report("reranked", lambda j: np.argsort(-model.decision_function(X[j]), kind="stable"))
weights = [f"{n} {w:+.2f}" for n, w in zip(NAMES, model[-1].coef_[0], strict=True)]
print("weights:", ", ".join(weights[:3]))
print("        ", ", ".join(weights[3:]))
