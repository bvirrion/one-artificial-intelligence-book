"""Search relevance on the generated shop (chapter 18)."""
import re
from collections import Counter

import numpy as np
from lab.rankmetrics import ndcg_at_k
from searchshop import KINDS, catalogue, judgements, queries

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


judged = test[:100]  # the hundred queries a team had judged by hand
fresh = queries(items, 1_000, seed=2)  # queries the shop will see next
fresh_grade = judgements(items, fresh)


def mrr(qs, g, k1, b):
    return judge(np.stack([bm25(q.text, k1, b) for q in qs]), g)[0]


grid = [(k1, b) for k1 in (0.3, 0.6, 1.2, 2.0, 3.0)
        for b in (0.0, 0.25, 0.5, 0.75, 1.0)]
on_judged = {kb: mrr(judged, grade[:100], *kb) for kb in grid}
best = max(grid, key=on_judged.get)
print(f"k1, b chosen on the judged queries: {best}")
print(f"MRR on the 100 judged queries: default {on_judged[(1.2, 0.75)]:.3f}, "
      f"chosen {on_judged[best]:.3f}")
default, chosen = mrr(fresh, fresh_grade, 1.2, 0.75), mrr(fresh, fresh_grade, *best)
print(f"MRR on 1,000 fresh queries:    default {default:.3f}, chosen {chosen:.3f}")
