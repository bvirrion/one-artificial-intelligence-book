"""lab.rag (Book 16 ch. 7-12): chunks are spans of their document; BM25 ranks by shared rare
words; fusion and filters behave as documented; questions point at their answers; the
extractive answerer quotes a sentence of the chunk it cites."""
import numpy as np
import pytest
from lab.rag import (
    BM25Index,
    Question,
    Store,
    chunk,
    definitions,
    extract,
    first_hit,
    first_sentence_questions,
    fuse,
    holds,
    term_questions,
    words,
)

TEXT = "A dune is a hill of sand. Wind moves it.\n\nA moraine is a ridge of till. Ice leaves it."
DOCS = [("earth", "e/1", TEXT), ("biology", "b/1", "An enzyme is a protein that speeds a reaction.")]


def test_chunks_are_spans():
    for boundary in (None, "paragraph"):
        cs = chunk("d", TEXT, 30, 5, boundary=boundary, meta={"k": 1})
        assert all(TEXT[c.start:c.end] == c.text and c.meta == {"k": 1} for c in cs)
    whole = chunk("d", TEXT, 200, boundary="paragraph")
    assert len(whole) == 1 and whole[0].id == "d#0"
    with pytest.raises(ValueError):
        chunk("d", TEXT, 10, 10)


def test_bm25_and_fuse():
    index = BM25Index().build(["sand dune sand", "ice ridge", "sand"])
    assert [i for i, _ in index.search("dune", 3)] == [0]
    assert index.idf("dune") > index.idf("sand") and words("A-b C") == ["a", "b", "c"]
    assert fuse([[1, 2], [2, 3]]) == [2, 1, 3]


def test_store_filters_and_deletes():
    s = Store(embed=lambda texts: np.eye(4)[[len(t) % 4 for t in texts]])
    s.add(chunk("e/1", TEXT, 200, boundary="paragraph", meta={"lang": "en"}))
    s.add(chunk("b/1", DOCS[1][2], 200, meta={"lang": "fr"}))
    assert s.search("dune", 2, mode="lexical")[0].doc_id == "e/1"
    assert s.search("dune", 2, mode="lexical", where={"lang": "fr"}) == []
    assert s.search("dune", 2, mode="lexical", where={"missing": 1}) == []
    assert len(s.search("enzyme", 2, mode="hybrid")) == 2
    assert s.delete("e/1") == 1 and len(s) == 1 and s.vectors.shape == (1, 4)


def test_questions_point_at_their_answers():
    found = definitions(DOCS)
    assert set(found) == {"dune", "moraine", "enzyme"}
    for (_, q), (_, _, text) in ((found["moraine"][0], DOCS[0]), (found["enzyme"][0], DOCS[1])):
        assert text[q.start:q.end] == q.answer
    assert found["enzyme"][0][1].question == "What is an enzyme?"
    assert term_questions(DOCS, per_domain=1) == term_questions(DOCS, per_domain=1)
    assert len(term_questions(DOCS, per_domain=1)) == 2
    q = Question("x", "Ice leaves it.", "e/1", TEXT.index("Ice"), len(TEXT))
    cs = chunk("e/1", TEXT, 200, boundary="paragraph")
    assert holds(cs[0], q) and first_hit(cs, q) == 1


def test_first_sentence_questions_remove_the_question():
    para = ("The first sentence of this paragraph is the question here. "
            + "The second sentence is the answer and it is long enough to count as one. "
            + "A third sentence follows so that the paragraph has three of them in all, ok. " * 4)
    docs = [("d", f"d/{i}", para) for i in range(3)]
    new, qs = first_sentence_questions(docs, n=2)
    assert len(qs) == 2 and all(q.question not in dict((i, t) for _, i, t in new)[q.doc_id]
                                for q in qs)


def test_extract_quotes_a_sentence_of_the_cited_chunk():
    s = Store()
    s.add([c for _, d, t in DOCS for c in chunk(d, t, 200, boundary="paragraph")])
    a = extract(s, "What is a moraine?")
    assert a.text == "A moraine is a ridge of till." and a.text in a.chunk.text
    assert 0 < a.coverage < 1 and extract(s, "zzz qqq") is None
