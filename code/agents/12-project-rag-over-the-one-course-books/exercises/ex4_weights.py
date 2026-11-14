"""Exercise 4: the answerer's weights: leave words of the question out of the sum that picks
the sentence, and count the answers that quote the source sentence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.rag import SENTENCE, words  # noqa: E402
from project import QUESTIONS, STORE  # noqa: E402


def quote(question, drop):  # extract, with the words of drop weighing nothing
    top = STORE.search(question, 5, mode="lexical")
    weight = {w: STORE._bm25.idf(w) for w in set(words(question)) - drop}
    best, text = -1.0, ""
    for c in top:
        for s in (s for p in c.text.split("\n\n") for s in SENTENCE.split(p)):
            got = sum(v for w, v in weight.items() if w in set(words(s)))
            best, text = (got, s) if got > best else (best, text)
    return text


for drop in (set(), {"what"}, {"what", "is", "a", "an"}):
    right = sum(quote(q.question, drop) == q.answer for _, q in QUESTIONS)
    print(f"weightless {sorted(drop)!s:28} quotes the source {right} of {len(QUESTIONS)}")
