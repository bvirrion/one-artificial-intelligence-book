import numpy as np
from lab.rag import first_hit
from rewrite import expand, feedback
from setup import load

qs, chunks, bm25, first, test = load()


def measure(name, rewrite):
    found = [[chunks[i] for i, _ in bm25.search(rewrite(q.question), 50)] for q in qs]
    ranks = np.array([first_hit(f, q) for f, q in zip(found, qs, strict=True)])
    rr = np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0)
    at5 = np.mean((ranks > 0) & (ranks <= 5))
    at50 = np.mean(ranks > 0)
    print(f"{name:22} MRR {rr.mean():.3f}  recall at 5 {at5:.3f}  at 50 {at50:.3f}")
    return ranks


measure("as asked", lambda q: q)
measure("word-vector neighbours", lambda q: expand(q, bm25))
measure("feedback", lambda q: feedback(q, bm25, chunks))
q = qs[762].question
print(f"asked:      {q[:80]}\nneighbours: {expand(q, bm25)[len(q) + 1:][:80]}\n"
      f"feedback:   {feedback(q, bm25, chunks)[len(q) + 1:][:80]}")
