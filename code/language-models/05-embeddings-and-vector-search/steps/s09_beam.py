import heapq

import numpy as np
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers[:5000], vectors, a=1e-4)
q = embed_paragraphs(queries[:5000:5], vectors, a=1e-4)
scores = x @ x.T
np.fill_diagonal(scores, -2)
links = np.argsort(-scores, axis=1)[:, :8]
del scores
truth = ExactIndex().build(x).search(q, 10)


def beam(v, start, ef, limit=100_000):
    seen = {start}
    s = float(x[start] @ v)
    frontier, best = [(-s, start)], [(s, start)]
    expanded = 0
    while frontier and expanded < limit:
        score, i = heapq.heappop(frontier)
        if -score < best[0][0] and len(best) >= ef:
            break
        expanded += 1
        for j in links[i].tolist():
            if j not in seen:
                seen.add(j)
                s = float(x[j] @ v)
                if len(best) < ef or s > best[0][0]:
                    heapq.heappush(frontier, (-s, j))
                    heapq.heappush(best, (s, j))
                    if len(best) > ef:
                        heapq.heappop(best)
    return [j for _, j in sorted(best, reverse=True)], expanded


for ef in (10, 40, 160):
    runs = [beam(v, 0, ef) for v in q]
    found = np.array([r[0][:10] for r in runs])
    mean = np.mean([r[1] for r in runs])
    print(f"ef {ef:4d}: expanded {mean:6.1f} nodes, recall at 10 {recall_at_k(found, truth):.3f}")
