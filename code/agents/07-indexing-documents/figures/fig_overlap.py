"""Data for chapter 7's overlap chart, measured: recall at 5 (a chunk holds the answer whole,
and holds part of it) for fixed chunks of 400 characters searched by BM25, against the
overlap, with the characters stored over the corpus's, as in s04."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name
OVERLAPS = (0, 40, 80, 100, 150, 200, 250, 300, 350)


def main():
    sys.path.insert(0, str(HERE / "steps"))
    from lab.rag import BM25Index, chunk
    from questions import questions, touched, whole

    docs, items = questions()
    corpus = sum(len(text) for _, _, text in docs)
    rows = ["overlap,chunks,whole,part,stored"]
    for overlap in OVERLAPS:
        chunks = [c for _, d, text in docs for c in chunk(d, text, 400, overlap)]
        index = BM25Index().build([c.text for c in chunks])
        found = [[chunks[i] for i, _ in index.search(it.question, 5)] for it in items]
        ok = sum(whole(f, it) for f, it in zip(found, items, strict=True)) / len(items)
        part = sum(touched(f, it) for f, it in zip(found, items, strict=True)) / len(items)
        stored = sum(len(c.text) for c in chunks) / corpus
        rows.append(f"{overlap},{len(chunks)},{ok:.3f},{part:.3f},{stored:.2f}")
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlap.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
