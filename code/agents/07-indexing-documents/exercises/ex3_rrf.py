"""Exercise 3: reciprocal rank fusion of two short lists, by hand and with fuse()."""
from lab.rag import fuse

names = "ABCXY"
lexical, dense = ["X", "A", "Y"], ["B", "C", "Y"]
for k in (60, 0):
    score = {}
    for ranking in (lexical, dense):
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0) + 1 / (k + rank)
    order = fuse([[names.index(x) for x in lexical], [names.index(x) for x in dense]], k)
    print(f"k = {k:2d}: " + ", ".join(f"{x} {score[x]:.4f}" for x in "XABCY")
          + f"; fuse() ranks {' '.join(names[i] for i in order)}")
