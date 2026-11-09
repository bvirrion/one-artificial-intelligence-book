import numpy as np
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers[:5000], vectors, a=1e-4)
q = embed_paragraphs(queries[:5000:5], vectors, a=1e-4)
scores = x @ x.T
np.fill_diagonal(scores, -2)
links = np.argsort(-scores, axis=1)[:, :8]
del scores
truth = ExactIndex().build(x).search(q, 1)[:, 0]


def greedy(v, start):
    current, hops = start, 0
    while True:
        best = links[current][np.argmax(x[links[current]] @ v)]
        if x[best] @ v <= x[current] @ v:
            return current, hops
        current, hops = best, hops + 1


found = [greedy(v, 0) for v in q]
ends = np.array([f[0] for f in found])
print(f"{len(x)} vectors, 8 links each, every search from vector 0")
print(f"mean hops {np.mean([f[1] for f in found]):.1f}; reached the true nearest: {(ends == truth).mean():.3f}")
gap = (q * x[truth]).sum(axis=1) - (q * x[ends]).sum(axis=1)
print(f"stuck at a local best on {(ends != truth).sum()} of {len(q)} queries, median similarity lost "
      f"{np.median(gap[ends != truth]):.3f}")
