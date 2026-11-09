import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
from lab.corpus import load_documents

docs = load_documents("base")
vocab = [w for w, _ in Counter(re.findall(r"[a-z]+", "".join(t for _, _, t in docs).lower())).most_common(10_000)]
index = {w: i for i, w in enumerate(vocab)}


def ppmi(text, window=5):
    ids = np.array([index.get(w, -1) for w in re.findall(r"[a-z]+", text.lower())])
    n = len(vocab)
    total = sp.csr_matrix((n, n), dtype=np.float32)
    for gap in range(1, window + 1):
        a, b = ids[:-gap], ids[gap:]
        keep = (a >= 0) & (b >= 0)
        total = total + sp.coo_matrix((np.ones(keep.sum(), np.float32), (a[keep], b[keep])), shape=(n, n)).tocsr()
    C = (total + total.T).tocoo()
    row = np.asarray(C.tocsr().sum(axis=1)).ravel()
    pmi = np.log(C.data * row.sum() / (row[C.row] * row[C.col]))
    keep = pmi > 0
    return sp.csr_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=C.shape)


def neighbours(M, word, k=5):
    v = M[index[word]].toarray().ravel()
    norms = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    scores = np.asarray(M @ v).ravel() / (norms * np.linalg.norm(v) + 1e-12)
    scores[index[word]] = -1
    return [vocab[i] for i in np.argsort(-scores)[:k]]


DOMAINS = ("math", "physics", "chemistry", "biology", "quant")
by_domain = {d: "".join(t for dom, _, t in docs if dom == d) for d in DOMAINS}
spaces = {d: ppmi(t) for d, t in by_domain.items()}
for word in ("field", "bond", "power", "model"):
    for domain, M in spaces.items():
        print(f"{word:7} {domain:8} {neighbours(M, word)}")
