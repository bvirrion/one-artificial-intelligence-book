"""Exercise 7: the neighbour heuristic against plain nearest M, on our vectors and on tight clusters."""

import numpy as np
from lab.retrieval import (
    ExactIndex,
    HNSWIndex,
    embed_paragraphs,
    first_sentence_task,
    load_vectors,
    normalise,
    recall_at_k,
)


class Nearest(HNSWIndex):
    def _select(self, candidates, m):
        return [j for _, j in candidates[:m]]


def score(x, q, name):
    truth = ExactIndex().build(x).search(q, 10)
    for cls in (HNSWIndex, Nearest):
        index = cls(M=8, ef_construction=64, ef_search=20).build(x)
        print(f"{name:9} {cls.__name__:10} recall at 10 {recall_at_k(index.search(q, 10), truth):.3f}")


vectors = load_vectors()
queries, answers, _ = first_sentence_task()
score(
    embed_paragraphs(answers[:4000], vectors, a=1e-4),
    embed_paragraphs(queries[:4000:10], vectors, a=1e-4),
    "paragraphs",
)
rng = np.random.default_rng(0)
centres = normalise(rng.standard_normal((40, 100), dtype=np.float32))
x = normalise(centres[rng.integers(40, size=4000)] + 0.05 * rng.standard_normal((4000, 100), dtype=np.float32))
q = normalise(centres[rng.integers(40, size=400)] + 0.05 * rng.standard_normal((400, 100), dtype=np.float32))
score(x, q, "clusters")
levels = [int(-np.log(1 - u) / np.log(16)) for u in np.random.default_rng(1).random(100_000)]
print(
    "share of levels at least 1, 2, 3 with M = 16:",
    [round(float(np.mean(np.array(levels) >= k)), 5) for k in (1, 2, 3)],
)
