import time

import numpy as np
from cross import load as load_cross
from features import pair_features
from rewrite import feedback
from setup import load

qs, chunks, bm25, first, test = load()
score, _ = load_cross()
unseen = [qs[j].question for j, t in enumerate(test) if t]


def per_query(name, work):
    start = time.perf_counter()
    for q in unseen:
        work(q)
    ms = 1000 * (time.perf_counter() - start) / len(unseen)
    print(f"{name:40} {ms:7.1f} ms a query")


per_query("BM25, top 50", lambda q: bm25.search(q, 50))
per_query("features of the top 50", lambda q: pair_features(
    q, [i for i, _ in bm25.search(q, 50)], chunks, bm25))
per_query("CROSS on the top 20", lambda q: score(
    q, [chunks[i].text for i, _ in bm25.search(q, 20)]))
per_query("feedback rewrite and its search",
          lambda q: bm25.search(feedback(q, bm25, chunks), 50))
pieces = [sum(1 for p in chunks[i].text.split("\n\n") if p.strip())
          for j, t in enumerate(test) if t for i in first[j][:20]]
print(f"paragraphs CROSS reads a query: {20 * np.mean(pieces):.1f}")
