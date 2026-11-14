"""What chapter 12's project promises: questions name only the term and point at their source;
the graders read the reply's lines; the system replies a sentence and the chunk it is cited from."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Item  # noqa: E402
from project import (  # noqa: E402
    ANSWERS,
    BY_ID,
    CITATIONS,
    DOCS,
    QUESTIONS,
    RETRIEVAL,
    answer,
    cites,
    rank,
)


def test_questions_name_the_term_and_point_at_their_source():
    texts = {doc_id: text for _, doc_id, text in DOCS}
    assert len(QUESTIONS) == 325 and len({q.question for _, q in QUESTIONS}) == 325
    for _, q in QUESTIONS:
        assert texts[q.doc_id][q.start:q.end] == q.answer
        term = q.question.split(" ", 3)[3].rstrip("?")
        assert q.answer.startswith(("A " + term + " ", "An " + term + " "))
    assert [i.id for i in RETRIEVAL.items][:2] == ["rag-retrieval-000", "rag-retrieval-001"]


def test_graders_read_the_reply():
    item = RETRIEVAL.items[0]
    doc_id, start, end = item.meta["source"]
    holder = next(c for c in BY_ID.values() if c.doc_id == doc_id and c.start <= start
                  and c.end >= end)
    other = next(c for c in BY_ID.values() if c.doc_id != doc_id)
    assert rank(item, f"{other.id}\n{holder.id}").score == 0.5
    assert rank(item, other.id).passed is False
    assert cites(item, f"some sentence\n[{holder.id}]") and not cites(item, f"x\n[{other.id}]")
    assert not cites(item, "I found nothing on that.")
    stray = Item("x", "What is a q?", "", {"source": (doc_id, start, end)})
    assert not cites(stray, "x\n[nowhere#0]")


def test_system_replies_a_quoted_sentence_and_its_chunk():
    for _, q in QUESTIONS[:20]:
        quote, cited = answer(q.question).rsplit("\n", 1)
        assert quote in BY_ID[cited.strip("[]")].text
    assert answer("zzqx qqzz?") == "I found nothing on that."
    assert ANSWERS.fingerprint() != CITATIONS.fingerprint()
