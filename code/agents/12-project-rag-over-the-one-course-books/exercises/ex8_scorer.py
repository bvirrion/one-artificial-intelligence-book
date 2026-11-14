"""Exercise 8: a second answerer that scores the sentences of the top 5 chunks by BM25 among
themselves, compared with the first, paired, on the citation suite."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Scripted, run  # noqa: E402
from lab.rag import SENTENCE, BM25Index  # noqa: E402
from project import CITATIONS, STORE, answer  # noqa: E402


def answer_bm25(question):
    pairs = [(s, c) for c in STORE.search(question, 5, mode="lexical")
             for p in c.text.split("\n\n") for s in SENTENCE.split(p)]
    best = BM25Index().build([s for s, _ in pairs]).search(question, 1)
    if not best:
        return "I found nothing on that."
    s, c = pairs[best[0][0]]
    return f"{s}\n[{c.id}]"


a = run(CITATIONS, Scripted(answer, "idf sum"), cache=False)
b = run(CITATIONS, Scripted(answer_bm25, "sentence BM25"), cache=False)
print(f"idf sum       {a.score()['all'].fmt()}\nsentence BM25 {b.score()['all'].fmt()}")
print(a.compare(b).line())
