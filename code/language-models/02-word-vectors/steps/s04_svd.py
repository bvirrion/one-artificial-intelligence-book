import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
from lab.corpus import load_text
from lab.runcache import atomic_save, cache_dir
from scipy.sparse.linalg import svds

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


def ppmi(C):
    C = C.tocoo()
    row = np.asarray(C.tocsr().sum(axis=1)).ravel()
    total = row.sum()
    pmi = np.log(C.data * total / (row[C.row] * row[C.col]))
    keep = pmi > 0
    print(f"{keep.mean():.3f} of the non-zero cells have a positive PMI")
    return sp.csr_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=C.shape)


P = ppmi(C)
print("after PPMI:")
for word in PROBES:
    print(f"{word:8} {neighbours(P, word)}")


def median_rank(M, sample):
    """Median frequency rank (0 is the commonest word) of the neighbours of some mid-frequency words."""
    return int(np.median([index[n] for w in sample for n in neighbours(M, w)]))


sample = vocab[1000:1100]
print(f"median frequency rank of neighbours: raw counts {median_rank(C, sample)}, PPMI {median_rank(P, sample)}")


U, S, _ = svds(P.astype(np.float64), k=100, random_state=0)
order = np.argsort(-S)
U, S = U[:, order], S[order]
print(f"top singular values {S[:3].round(1)}, the 100th {S[-1]:.1f}")
for name, X in (("weight 1", U * S), ("weight 0", U)):
    print(f"SVD, {name}:")
    for word in PROBES:
        print(f"{word:8} {neighbours(X, word)}")

atomic_save({"vocab": vocab, "U": U, "S": S}, cache_dir() / "lm02-svd.pt")
