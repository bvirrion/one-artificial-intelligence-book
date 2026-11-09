"""Exercise 8: spend the budget after the index. Rerank the top 100 by shared rare words."""

import math
import re
from collections import Counter

import numpy as np
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
rows = np.arange(0, len(queries), 7)
x = embed_paragraphs(answers, vectors, a=1e-4)
q = embed_paragraphs([queries[i] for i in rows], vectors, a=1e-4)
top = ExactIndex().build(x).search(q, 100)
r1, r10, r100 = (recall_at_k(top[:, :k], rows) for k in (1, 10, 100))
print(f"exact, top 1 {r1:.3f}, top 10 {r10:.3f}, top 100 {r100:.3f}")


def words(s):
    return set(re.findall(r"[a-z]+", s.lower()))


sets = [words(a) for a in answers]
df = Counter(w for s in sets for w in s)
idf = {w: math.log(len(sets) / n) for w, n in df.items()}
out = np.zeros_like(top)
for r, row in enumerate(top):
    query = words(queries[rows[r]])
    score = [sum(idf.get(w, 0.0) for w in query & sets[j]) for j in row]
    out[r] = row[np.argsort(-np.array(score), kind="stable")]
print(f"reranked, top 1 {recall_at_k(out[:, :1], rows):.3f}, top 10 {recall_at_k(out[:, :10], rows):.3f}")
