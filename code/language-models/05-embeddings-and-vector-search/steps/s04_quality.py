import numpy as np
from lab.retrieval import ExactIndex, embed_paragraphs, first_sentence_task, load_vectors, recall_at_k

vectors = load_vectors()
queries, answers, _ = first_sentence_task()
rows = np.arange(0, len(queries), 7)
odd, even = rows[1::2], rows[0::2]
print(f"{len(answers)} answers; {len(odd)} queries to choose on, {len(even)} to report on")


def score(a, chosen):
    x = embed_paragraphs(answers, vectors, a=a)
    q = embed_paragraphs([queries[i] for i in chosen], vectors, a=a)
    found = ExactIndex().build(x).search(q, 10)
    return recall_at_k(found[:, :1], chosen), recall_at_k(found, chosen)


for a in (None, 1e-2, 1e-3, 1e-4):
    r1, r10 = score(a, odd)
    print(f"a = {a!s:7} choose: recall at 1 {r1:.3f}, at 10 {r10:.3f}")
r1, r10 = score(None, even)
print(f"report, plain mean: at 1 {r1:.3f}, at 10 {r10:.3f}")
r1, r10 = score(1e-4, even)
print(f"report, a = 0.0001: at 1 {r1:.3f}, at 10 {r10:.3f}")
