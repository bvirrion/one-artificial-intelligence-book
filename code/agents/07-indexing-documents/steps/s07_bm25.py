import numpy as np
from lab.rag import BM25Index, chunk, words
from questions import questions, whole

docs, items = questions()
chunks = [c for _, d, text in docs for c in chunk(d, text, 800, boundary="paragraph")]


def shared(index, query):
    """The plainest lexical score: how many of the query's distinct words a chunk contains."""
    out = np.zeros(index.n)
    for term in set(words(query)):
        if term in index.postings:
            out[index.postings[term][0]] += 1
    return out


def recall(score):
    found = [[chunks[i] for i in np.argsort(-score(it.question), kind="stable")[:5]]
             for it in items]
    return sum(whole(f, it) for f, it in zip(found, items, strict=True)) / len(items)


bm25 = BM25Index().build([c.text for c in chunks])
print(f"shared words                 {recall(lambda q: shared(bm25, q)):.3f}")
for k1, b in ((1.2, 0.75), (1.2, 0.0), (0.0, 0.75), (2.0, 0.75)):
    index = BM25Index(k1, b).build([c.text for c in chunks])
    print(f"BM25 k1 {k1:.1f} b {b:.2f}           {recall(index.scores):.3f}")
print("idf of 'the' {:.3f}, of 'refraction' {:.3f}, of 'snell' {:.3f}".format(
    *(bm25.idf(t) for t in ("the", "refraction", "snell"))))
