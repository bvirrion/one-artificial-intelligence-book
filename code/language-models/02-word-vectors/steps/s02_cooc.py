import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
from lab.corpus import load_text

words = re.findall(r"[a-z]+", load_text("base").lower())
counts = Counter(words)
vocab = [w for w, _ in counts.most_common(10_000)]
index = {w: i for i, w in enumerate(vocab)}
ids = np.array([index.get(w, -1) for w in words])
print(f"{len(ids)} positions, {(ids >= 0).mean():.4f} in the vocabulary")


def cooccurrences(ids, window=5):
    n = len(vocab)
    total = sp.csr_matrix((n, n), dtype=np.float32)
    for gap in range(1, window + 1):
        a, b = ids[:-gap], ids[gap:]
        keep = (a >= 0) & (b >= 0)
        total = total + sp.coo_matrix((np.ones(keep.sum(), np.float32), (a[keep], b[keep])), shape=(n, n)).tocsr()
    return (total + total.T).tocsr()


C = cooccurrences(ids)
print(f"C: {C.shape}, {C.nnz} non-zero, {C.nnz / C.shape[0] ** 2:.4f} of the cells, total {C.sum():.0f}")


def neighbours(M, word, k=6):
    v = M[index[word]]
    v = v.toarray().ravel() if sp.issparse(v) else np.asarray(v).ravel()
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel()) if sp.issparse(M) else np.linalg.norm(M, axis=1)
    scores = np.asarray(M @ v).ravel() / (norms * np.linalg.norm(v) + 1e-12)
    scores[index[word]] = -1
    return [vocab[i] for i in np.argsort(-scores)[:k]]


PROBES = ("heat", "protein", "acid", "price", "theorem", "river")
for word in PROBES:
    print(f"{word:8} {neighbours(C, word)}")
