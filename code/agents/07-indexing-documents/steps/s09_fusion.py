from lab.rag import BM25Index, chunk, fuse
from lab.retrieval import ExactIndex, embed_paragraphs, load_vectors
from questions import questions, whole

docs, items = questions()
chunks = [c for _, d, text in docs for c in chunk(d, text, 800, boundary="paragraph")]
vectors = load_vectors()  # Book 5 ch. 2's word vectors: 10,000 words, 100 dimensions


def recall(ranked):
    found = [[chunks[i] for i in r[:5]] for r in ranked]
    return sum(whole(f, it) for f, it in zip(found, items, strict=True)) / len(items)


bm25 = BM25Index().build([c.text for c in chunks])
lexical = [[i for i, _ in bm25.search(it.question, 100)] for it in items]
print(f"lexical, BM25                        {recall(lexical):.3f}")
x = embed_paragraphs([c.text for c in chunks], vectors, a=1e-3)
q = embed_paragraphs([it.question for it in items], vectors, a=1e-3)
dense = ExactIndex().build(x).search(q, 100).tolist()
print(f"dense, word vectors                  {recall(dense):.3f}")
for k, w in ((60, 1.0), (10, 1.0), (60, 0.3), (60, 0.1)):  # w: the dense list's weight
    fused = [fuse([lx, dn], k, weights=[1.0, w])
             for lx, dn in zip(lexical, dense, strict=True)]
    print(f"fused, k = {k:<2d}, dense weight {w:.1f}      {recall(fused):.3f}")
fused = [fuse([lx, dn]) for lx, dn in zip(lexical, dense, strict=True)]
wins = {"lexical only": 0, "dense only": 0, "both": 0, "fused only": 0}
for lx, dn, fu, it in zip(lexical, dense, fused, items, strict=True):
    hit = [whole([chunks[i] for i in r[:5]], it) for r in (lx, dn, fu)]
    key = ("both" if hit[0] and hit[1] else "lexical only" if hit[0] else
           "dense only" if hit[1] else "fused only" if hit[2] else None)
    if key:
        wins[key] += 1
print(wins)
