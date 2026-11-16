"""Worked design: retrieval for a support assistant (chapter 27)."""
import numpy as np
from envelope import q
from sklearn.cluster import KMeans

index = q(200e3 * 8, "chunk") * q(384 * 4, "B/chunk")
print(f"full index: 1.6 M chunks, {index.to('GB'):.2f} GB of float32 vectors")
rng = np.random.default_rng(0)  # a small stand-in: 40,000 clustered unit vectors
centres = rng.standard_normal((400, 64))
x = centres[rng.integers(0, 400, 40_000)] + 0.6 * rng.standard_normal((40_000, 64))
x /= np.linalg.norm(x, axis=1, keepdims=True)
queries = x[rng.choice(40_000, 500, replace=False)]
queries = queries + 0.3 * rng.standard_normal((500, 64))
truth = np.argsort(-queries @ x.T, axis=1)[:, :10]  # exact top 10 by inner product
lists = KMeans(n_clusters=200, n_init=1, random_state=0).fit(x)
members = [np.flatnonzero(lists.labels_ == c) for c in range(200)]
print("inverted lists: 200 clusters; probe the nearest lists and score their members")
print("  lists probed   share of vectors scored   recall at 10")
for probe in (1, 2, 4, 8, 16, 32):
    near = np.argsort(-queries @ lists.cluster_centers_.T, axis=1)[:, :probe]
    hits, scored = 0, 0
    for qv, lists_q, true in zip(queries, near, truth, strict=True):
        cand = np.concatenate([members[c] for c in lists_q])
        top = cand[np.argsort(-(x[cand] @ qv))[:10]]
        hits, scored = hits + len(np.intersect1d(top, true)), scored + len(cand)
    print(f"  {probe:12d}   {scored / 500 / 40_000:23.3f}   {hits / 5000:12.3f}")
