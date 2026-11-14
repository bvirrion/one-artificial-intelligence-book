"""Data for chapter 7's chunk-size chart, measured: recall at 5 (a chunk holds the answer
whole) against chunk size, for fixed-size chunks searched by BM25, by Book 5's word vectors,
and by the two fused with reciprocal rank fusion (k = 60, equal weights): s03, s09."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name
SIZES = (100, 200, 400, 800, 1600, 3200)


def main():
    sys.path.insert(0, str(HERE / "steps"))
    from lab.rag import BM25Index, chunk, fuse
    from lab.retrieval import ExactIndex, embed_paragraphs, load_vectors
    from questions import questions, whole

    docs, items = questions()
    vectors = load_vectors()
    q = embed_paragraphs([it.question for it in items], vectors, a=1e-3)
    rows = ["size,chunks,lexical,dense,fused"]
    for size in SIZES:
        chunks = [c for _, d, text in docs for c in chunk(d, text, size)]
        bm25 = BM25Index().build([c.text for c in chunks])
        lexical = [[i for i, _ in bm25.search(it.question, 100)] for it in items]
        x = embed_paragraphs([c.text for c in chunks], vectors, a=1e-3)
        dense = ExactIndex().build(x).search(q, 100).tolist()
        fused = [fuse([lx, dn]) for lx, dn in zip(lexical, dense, strict=True)]
        r = [sum(whole([chunks[i] for i in ranked[:5]], it)
                 for ranked, it in zip(lists, items, strict=True)) / len(items)
             for lists in (lexical, dense, fused)]
        rows.append(f"{size},{len(chunks)},{r[0]:.3f},{r[1]:.3f},{r[2]:.3f}")
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "size.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
