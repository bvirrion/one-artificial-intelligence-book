"""How many of the first ten results for the type queries are items whose seller repeated
the product's name, under tf-idf and under BM25 with three values of k1."""
import numpy as np
import skit as K

stuffed = np.array([K.terms(d).count(it.type) >= 5  # title, description and 3 more
                    for d, it in zip(K.docs, K.items, strict=True)])
rows = K.kind == "type"
print(f"items whose seller repeated the name: {stuffed.sum()} of {len(stuffed)}")
print("scoring          stuffed items in the first ten   MRR on type queries")
typed = [q for q, keep in zip(K.test, rows, strict=True) if keep]
runs = {"tf-idf": np.stack([K.tfidf(q.text) for q in typed])}
for k1 in (0.3, 1.2, 3.0, 10.0):
    runs[f"BM25, k1 = {k1}"] = np.stack([K.bm25(q.text, k1=k1) for q in typed])
for name, s in runs.items():
    top = np.argsort(-s, axis=1, kind="stable")[:, :10]
    print(f"{name:16s} {stuffed[top].mean() * 10:24.2f} {K.judge(s, K.grade[rows])[0]:21.3f}")
