import numpy as np
from lab.rag import BM25Index, chunk, words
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
for a in (None, 1e-3):  # a plain mean of word vectors, and Book 5's weighted mean
    x = embed_paragraphs([c.text for c in chunks], vectors, a)
    q = embed_paragraphs([it.question for it in items], vectors, a)
    dense = ExactIndex().build(x).search(q, 100)
    print(f"dense, word vectors, a = {a!s:6}      {recall(dense):.3f}")
known = set(vectors["vocab"])
share = np.mean([w in known for it in items for w in words(it.question)])
print(f"words of the questions the vectors know: {share:.3f}")
