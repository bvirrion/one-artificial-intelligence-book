import numpy as np
from lab.retrieval import ExactIndex, HNSWIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
x = embed_paragraphs(answers[:5000], vectors, a=1e-4)
q = embed_paragraphs(queries[:5000:5], vectors, a=1e-4)
truth = ExactIndex().build(x).search(q, 10)
index = HNSWIndex(M=16, ef_construction=64).build(x)
print(f"layers: {[len(layer) for layer in index.links]} vectors; predicted fraction per layer 1 / M = {1 / 16:.4f}")
print(f"mean links on layer 0: {np.mean([len(v) for v in index.links[0].values()]):.1f}, limit {2 * index.M}")
for ef in (10, 20, 40, 80, 160):
    index.ef_search = ef
    print(f"ef {ef:4d}: neighbour recall at 10 {recall_at_k(index.search(q, 10), truth):.3f}")
