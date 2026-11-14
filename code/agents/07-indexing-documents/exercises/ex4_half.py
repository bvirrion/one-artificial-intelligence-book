"""Exercise 4: the dense list's weight in the fusion, chosen on half the questions and scored
on the other half."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import BM25Index, chunk, fuse  # noqa: E402
from lab.retrieval import ExactIndex, embed_paragraphs, load_vectors  # noqa: E402
from questions import questions, whole  # noqa: E402

docs, items = questions()
chunks = [c for _, d, text in docs for c in chunk(d, text, 800, boundary="paragraph")]
vectors = load_vectors()
bm25 = BM25Index().build([c.text for c in chunks])
lexical = [[i for i, _ in bm25.search(it.question, 100)] for it in items]
x = embed_paragraphs([c.text for c in chunks], vectors, a=1e-3)
q = embed_paragraphs([it.question for it in items], vectors, a=1e-3)
dense = ExactIndex().build(x).search(q, 100).tolist()
halves = {"tune": range(0, 400, 2), "test": range(1, 400, 2)}  # every other question


def recall(w, k, half):
    hits = [whole([chunks[i] for i in fuse([lexical[j], dense[j]], k, 5, [1.0, w])], items[j])
            for j in halves[half]]
    return sum(hits) / len(hits)


grid = [(w, k) for k in (10, 60) for w in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)]
scores = {wk: (recall(*wk, "tune"), recall(*wk, "test")) for wk in grid}
for (w, k), (tune, test) in scores.items():
    print(f"k {k:2d} dense weight {w:.2f}: tune {tune:.3f}  test {test:.3f}")
best = max(grid, key=lambda wk: scores[wk][0])
print(f"chosen on tune: k {best[1]}, weight {best[0]}; tune {scores[best][0]:.3f}, "
      f"test {scores[best][1]:.3f}; lexical alone on test {scores[(0.0, 60)][1]:.3f}")
