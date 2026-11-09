import numpy as np
from lab.retrieval import ExactIndex, IVFIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
rows = np.arange(0, len(queries), 7)
x = embed_paragraphs(answers, vectors, a=1e-4)
q = embed_paragraphs([queries[i] for i in rows], vectors, a=1e-4)
exact = ExactIndex().build(x)
truth = exact.search(q, 10)
ivf = IVFIndex(int(len(x) ** 0.5)).build(x)
print("         nprobe  neighbour recall at 10  answer recall at 10")
for nprobe in (1, 2, 4, 8, 16, 32):
    ivf.nprobe = nprobe
    found = ivf.search(q, 10)
    print(f"ivf {nprobe:10d} {recall_at_k(found, truth):23.3f} {recall_at_k(found, rows):20.3f}")
print(f"exact {'':8} {1:23.3f} {recall_at_k(truth, rows):20.3f}")
