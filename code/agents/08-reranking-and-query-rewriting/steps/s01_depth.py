import numpy as np
from lab.rag import first_hit
from setup import load

qs, chunks, bm25, first, test = load()
ranks = np.array([first_hit([chunks[i] for i in ids], q)
                  for ids, q in zip(first, qs, strict=True)])
test = np.array(test)
print(f"{len(qs)} questions, {test.sum()} of them on documents BASE never read; "
      f"{len(chunks)} chunks")
for k in (1, 5, 10, 20, 50):
    hit = (ranks > 0) & (ranks <= k)
    print(f"recall at {k:2d}: all {hit.mean():.3f}  test {hit[test].mean():.3f}")
rr = np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0)
print(f"MRR at 50: all {rr.mean():.3f}  test {rr[test].mean():.3f}")
j = next(j for j, r in enumerate(ranks) if test[j] and r == 14)
print(f"question {j}, answer at rank 14: {qs[j].question[:56]}")
