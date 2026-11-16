"""Search relevance on the generated shop (chapter 18)."""
import re
from collections import Counter

import numpy as np
import torch
from lab.rankmetrics import ndcg_at_k
from searchshop import KINDS, catalogue, judgements, queries, trained_dense

items = catalogue()  # lab.recsim's 2,000 items, each with a generated title and text
docs = [it.text for it in items]
test = queries(items, 1_000, seed=1)  # 250 queries of each kind
grade = judgements(items, test)  # 3: matches the query, 2: same type, 1: same category
kind = np.array([q.kind for q in test])


def terms(text):
    """Lower-case runs of letters and digits."""
    return re.findall(r"[a-z0-9]+", text.lower())


postings = {}  # term -> {document: how often the term occurs in it}
length = np.zeros(len(docs))
for d, text in enumerate(docs):
    words = terms(text)
    length[d] = len(words)
    for t, tf in Counter(words).items():
        postings.setdefault(t, {})[d] = tf
df = {t: len(p) for t, p in postings.items()}  # document frequency

N = len(docs)


def tfidf(query):
    """Sum over the query's terms of (1 + log tf) times log(N / df)."""
    s = np.zeros(N)
    for t in set(terms(query)):
        for d, tf in postings.get(t, {}).items():
            s[d] += (1 + np.log(tf)) * np.log(N / df[t])
    return s


def judge(scores, g=grade):
    """Mean reciprocal rank of the first item graded 3; nDCG at 10, gain 2^grade - 1."""
    ranked = np.take_along_axis(g, np.argsort(-scores, axis=1, kind="stable"), axis=1)
    rr = 1 / (1 + np.argmax(ranked == 3, axis=1))
    ndcg = ndcg_at_k(2.0 ** ranked - 1, 10, ideal=2.0 ** g - 1)
    return rr.mean(), ndcg.mean()


def table(models):
    """MRR by kind of query and in all, and nDCG at 10 in all, for each model."""
    print(f"{'MRR':22s}" + "".join(f"{k:>11s}" for k in (*KINDS, "all")) + "  nDCG@10")
    for name, s in models.items():
        mrr = [judge(s[kind == k], grade[kind == k])[0] for k in KINDS]
        m, n = judge(s)
        print(f"{name:22s}" + "".join(f"{v:11.3f}" for v in (*mrr, m)) + f" {n:8.3f}")


def bm25(query, k1=1.2, b=0.75):
    """Okapi BM25: idf times the term frequency saturated by k1 and normalised by the
    document's length with b."""
    s = np.zeros(N)
    for t in set(terms(query)):
        if t not in postings:
            continue
        idf = np.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
        d = np.fromiter(postings[t], dtype=int)
        tf = np.fromiter(postings[t].values(), dtype=float)
        norm = k1 * (1 - b + b * length[d] / length.mean())
        s[d] += idf * tf * (k1 + 1) / (tf + norm)
    return s


scores = {"tf-idf": np.stack([tfidf(q.text) for q in test]),
          "BM25": np.stack([bm25(q.text) for q in test])}


vocab = [t for t in postings if t.isalpha()]  # model numbers are not corrected


def distance(a, b):
    """Levenshtein distance: the fewest insertions, deletions and substitutions."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def correct(query):
    """Each unknown word replaced by the most frequent known word within two edits."""
    out = []
    for w in terms(query):
        if w not in postings:
            near = [(distance(w, v), -df[v], v) for v in vocab
                    if abs(len(v) - len(w)) < 3]
            edits, _, best = min(near)
            w = best if edits <= 2 else w
        out.append(w)
    return " ".join(out)


fixed = [correct(q.text) for q in test]
scores["BM25, spelling fixed"] = np.stack([bm25(t) for t in fixed])

query_tower, item_tower, report = trained_dense()  # chapter 15's recipe, cached
with torch.no_grad():
    item_vectors = item_tower(docs)


def dense(texts):
    """Cosine similarity of each query's vector with every item's."""
    with torch.no_grad():
        return (query_tower(texts) @ item_vectors.T).numpy()


scores["dense"] = dense([q.text for q in test])

lex, den = scores["BM25, spelling fixed"], scores["dense"]


def ranks(s):
    """Each item's rank, from 1, in each query's order."""
    r = np.empty(s.shape, dtype=int)
    order = np.argsort(-s, axis=1, kind="stable")
    np.put_along_axis(r, order, np.arange(1, s.shape[1] + 1)[None, :], axis=1)
    return r


def rrf(*models, k=60):
    """Reciprocal rank fusion: the sum over the models of 1 / (k + rank)."""
    return sum(1 / (k + ranks(s)) for s in models)


def minmax(s):
    """Each query's scores mapped onto 0 to 1."""
    lo, hi = s.min(axis=1, keepdims=True), s.max(axis=1, keepdims=True)
    return (s - lo) / np.maximum(hi - lo, 1e-12)


def per_query(s):
    """Reciprocal rank, nDCG at 10 and the grades in ranked order, per query."""
    ranked = np.take_along_axis(grade, np.argsort(-s, axis=1, kind="stable"), axis=1)
    rr = 1 / (1 + np.argmax(ranked == 3, axis=1))
    return rr, ndcg_at_k(2.0 ** ranked - 1, 10, ideal=2.0 ** grade - 1), ranked


print("               MRR   nDCG@10   mean grade at ranks 2 to 10")
for name, s in (("BM25, fixed", lex), ("dense", den)):
    rr, nd, ranked = per_query(s)
    later = ranked[:, 1:10].mean()
    print(f"{name:12s} {rr.mean():6.3f} {nd.mean():9.3f} {later:10.2f}")
r = int(np.argmax(kind == "type"))  # one type query, and two made-up first pages
g = grade[r]
exact, same, none = (np.flatnonzero(g == v) for v in (3, 2, 0))
pages = {"one exact item, then nothing": [exact[0], *none[:9]],
         "same type first, then exact": [*same[:1], *exact, *same[1:]][:10]}
print(f"query {test[r].text!r}:")
for name, page in pages.items():
    shown = g[page][None, :]
    rr = 1 / (1 + np.argmax(shown[0] == 3))
    nd = ndcg_at_k(2.0 ** shown - 1, 10, ideal=2.0 ** g[None, :] - 1)[0]
    print(f"  {name:28s} {shown[0].tolist()}  RR {rr:.3f}, nDCG {nd:.3f}")
