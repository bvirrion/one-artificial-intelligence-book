import sys
from pathlib import Path

from lab.retrieval import embed_paragraphs, load_vectors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
import retrieve as rv  # noqa: E402

queries = [rv.QUERIES[i] for i in rv.REPORT]
words = load_vectors()  # chapter 2's word vectors, weighted as in chapter 5
rows = [("word vectors, weighted mean", embed_paragraphs(rv.ANSWERS, words, a=1e-4),
         embed_paragraphs(queries, words, a=1e-4))]
for name in ("base", "encoder"):
    model, tok = rv.load(name)
    asked = rv.vectors(model, tok, queries).numpy()
    rows.append((f"{name} model, mean of features", rv.answer_vectors(name), asked))
print(f"{len(rv.REPORT):,} queries, {len(rv.ANSWERS):,} passages")
for name, passages, asked in rows:
    at1, at10 = rv.recall(passages, asked)
    print(f"  {name:31s} recall@1 {at1:.3f}   recall@10 {at10:.3f}")
