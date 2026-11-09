"""What the chapter's exercises and figures share: the words, the PPMI matrix, and the analogy set."""
import re
from collections import Counter

import numpy as np
import scipy.sparse as sp
from lab.corpus import load_text
from scipy.sparse.linalg import svds

words = re.findall(r"[a-z]+", load_text("base").lower())
vocab = [w for w, _ in Counter(words).most_common(10_000)]
index = {w: i for i, w in enumerate(vocab)}
ids = np.array([index.get(w, -1) for w in words])

RELATIONS = {
    "plural": "atom atoms cell cells protein proteins gene genes planet planets star stars river rivers "
    "mineral minerals electron electrons molecule molecules enzyme enzymes rock rocks",
    "past tense": "heat heated cool cooled form formed move moved measure measured produce produced "
    "change changed melt melted add added use used observe observed call called",
    "adjective": "acid acidic magnet magnetic atom atomic biology biological geology geological "
    "volcano volcanic metal metallic ocean oceanic electron electronic chemistry chemical "
    "history historical mathematics mathematical",
    "symbol": "sodium na iron fe copper cu gold au silver ag chlorine cl calcium ca magnesium mg "
    "zinc zn potassium k helium he lithium li",
    "unit": "energy joule force newton pressure pascal power watt voltage volt charge coulomb "
    "temperature kelvin frequency hertz resistance ohm capacitance farad mass kilogram current ampere",
}


def cooccurrences(window=5):
    n = len(vocab)
    total = sp.csr_matrix((n, n), dtype=np.float32)
    for gap in range(1, window + 1):
        a, b = ids[:-gap], ids[gap:]
        keep = (a >= 0) & (b >= 0)
        total = total + sp.coo_matrix((np.ones(keep.sum(), np.float32), (a[keep], b[keep])), shape=(n, n)).tocsr()
    return (total + total.T).tocsr()


def pmi_cells(C):
    C = C.tocoo()
    row = np.asarray(C.tocsr().sum(axis=1)).ravel()
    return C.row, C.col, np.log(C.data * row.sum() / (row[C.row] * row[C.col]))


def ppmi(C, shift=0.0):
    r, c, pmi = pmi_cells(C)
    pmi = pmi - shift
    keep = pmi > 0
    return sp.csr_matrix((pmi[keep], (r[keep], c[keep])), shape=C.shape)


def svd_space(P, dims=100, weight=1.0):
    U, S, _ = svds(P.astype(np.float64), k=dims, random_state=0)
    order = np.argsort(-S)
    return unit(U[:, order] * S[order] ** weight)


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def questions(pairs):
    tokens = pairs.split()
    pairs = [(tokens[i], tokens[i + 1]) for i in range(0, len(tokens), 2)]
    pairs = [(a, b) for a, b in pairs if a in index and b in index]
    return [(a, a2, b, b2) for a, a2 in pairs for b, b2 in pairs if a != b]


def offset(X, a, a2, b):
    return X @ (X[index[a2]] - X[index[a]] + X[index[b]])


def top(scores, excluded=()):
    scores = scores.copy()
    for w in excluded:
        scores[index[w]] = -np.inf
    return vocab[int(np.argmax(scores))]


def scorecard(X, relation):
    """Accuracy with the query words excluded, with nothing excluded, and of the nearest neighbour of b alone."""
    qs = questions(RELATIONS[relation])
    excl = np.mean([top(offset(X, a, a2, b), (a, a2, b)) == b2 for a, a2, b, b2 in qs])
    bare = np.mean([top(offset(X, a, a2, b)) == b2 for a, a2, b, b2 in qs])
    only_b = np.mean([top(X @ X[index[b]], (a, a2, b)) == b2 for a, a2, b, b2 in qs])
    return excl, bare, only_b
