"""What chapter 8's pieces promise: the questions moved into lab/rag.py remove the question and
keep the answer at its offsets; the features of a candidate follow their definitions; the
feedback rewrite adds only rare words the query lacks; CROSS's run name follows its settings,
and its sequence keeps the end of the question and fits the window."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from features import pair_features  # noqa: E402
from lab.rag import BM25Index, Chunk, first_hit, first_sentence_questions, holds  # noqa: E402

PARA = ("Glass bends light toward the normal as it enters. " + "Snell's law gives the angle "
        "from the two indices of refraction, measured in the lab. " + "A prism spreads white "
        "light into colours because the index depends on the wavelength, " * 3).strip()
DOCS = [("physics", f"p/{k}", "Intro line.\n\n" + PARA + "\n\nThe end.") for k in range(3)]


def test_questions_are_removed_and_answers_stay():
    docs, qs = first_sentence_questions(DOCS, n=2, seed=0)
    for q in qs:
        text = dict((d, t) for _, d, t in docs)[q.doc_id]
        assert q.question not in text and text[q.start:q.end] == q.answer
        assert q.answer.startswith("Snell's law")


def test_first_hit_counts_from_one_and_needs_the_whole_answer():
    docs, qs = first_sentence_questions(DOCS, n=1, seed=0)
    q = qs[0]
    inside = Chunk(q.doc_id, q.start - 1, q.end + 1, "")
    cut = Chunk(q.doc_id, q.start + 1, q.end, "")
    other = Chunk("elsewhere", q.start, q.end, "")
    assert holds(inside, q) and not holds(cut, q) and not holds(other, q)
    assert first_hit([other, cut, inside], q) == 3 and first_hit([cut], q) == 0


def test_features_follow_their_definitions():
    texts = ["snell law of refraction angle", "the cat sat on the mat", "law snell"]
    chunks = [Chunk("d", 0, len(t), t) for t in texts]
    bm25 = BM25Index().build(texts)
    rows = pair_features("snell law angle", [0, 2, 1], chunks, bm25)
    assert rows.shape == (3, 6)
    assert rows[:, 1] == pytest.approx(np.log([1, 2, 3]))  # log of the first stage's rank
    assert rows[0, 2] == 1.0 and rows[1, 2] == pytest.approx(2 / 3) and rows[2, 2] == 0.0
    assert rows[0, 4] == 1 and rows[1, 4] == 0  # (snell, law) in order, only in the first
    assert rows[0, 0] == pytest.approx(bm25.scores("snell law angle")[0])


def test_feedback_adds_only_new_rare_words():
    from rewrite import feedback

    texts = ["quartz crystal lattice silicon oxygen", "quartz crystal lattice silicon", "a b c"] + \
        [f"common words filler {k}" for k in range(20)]
    chunks = [Chunk("d", 0, len(t), t) for t in texts]
    bm25 = BM25Index().build(texts)
    out = feedback("quartz crystal", bm25, chunks, k=2, n=2)
    added = out.split()[2:]
    assert out.startswith("quartz crystal") and len(added) == 2
    assert set(added) <= {"lattice", "silicon", "oxygen"} and "quartz" not in added


def test_cross_name_and_sequence():
    import cross

    assert cross.stem(cross.CONFIG) == cross.stem(dict(cross.CONFIG))
    assert cross.stem(cross.CONFIG) != cross.stem({**cross.CONFIG, "steps": 1})
    from lab.base_model import base_model

    _, tok = base_model()
    long = "word " * 200
    ids = cross.sequence(tok, long + "end?", "paragraph " * 200)
    assert len(ids) == cross.WINDOW
    assert ids[:cross.QUESTION] == tok.encode(long + "end?")[-cross.QUESTION:]
