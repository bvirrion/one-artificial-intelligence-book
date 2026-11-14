"""What chapter 7's lab/rag.py promises: chunks are spans of their document, cut anywhere with an
overlap or packed on paragraphs; BM25 ranks rare words over common ones and saturates repeats;
fusion follows its formula and keeps the first-seen order on ties; the store filters inside the
search, returns nothing for an unknown key, and deletes by document."""
import math

import numpy as np
import pytest
from lab.rag import BM25Index, Chunk, Store, chunk, fuse, words

TEXT = "Alpha beta gamma. Delta epsilon.\n\nZeta eta theta iota.\n\nKappa lambda mu nu xi."


def test_chunks_are_spans_of_the_text():
    for size, overlap, boundary in ((10, 0, None), (10, 4, None), (30, 0, "paragraph")):
        for c in chunk("d", TEXT, size, overlap, boundary):
            assert c.text == TEXT[c.start:c.end] and len(c.text) <= size and c.id == f"d#{c.start}"


def test_fixed_windows_overlap():
    starts = [c.start for c in chunk("d", "x" * 25, 10, 4)]
    assert starts == [0, 6, 12, 18] and chunk("d", "x" * 25, 10, 4)[-1].end == 25
    with pytest.raises(ValueError):
        chunk("d", TEXT, 10, 10)


def test_paragraph_chunks_never_cut_a_short_paragraph():
    paras = TEXT.split("\n\n")
    for c in chunk("d", TEXT, 40, boundary="paragraph"):
        assert all(p in c.text or p not in TEXT[c.start - 2:c.end + 2] for p in paras)
    assert [c.text for c in chunk("d", TEXT, 1000, boundary="paragraph")] == [TEXT]
    long = chunk("d", "word " * 30, 40, 10, boundary="paragraph")
    assert len(long) > 1 and all(len(c.text) <= 40 for c in long)


def test_metadata_is_copied_per_chunk():
    meta = {"lang": "en"}
    cs = chunk("d", TEXT, 20, meta=meta)
    cs[0].meta["lang"] = "fr"
    assert cs[1].meta == {"lang": "en"} and meta == {"lang": "en"}


def test_bm25_idf_and_saturation():
    index = BM25Index().build(["the cat", "the dog", "the cat cat cat", "the bird"])
    assert index.idf("the") == pytest.approx(math.log(1 + 0.5 / 4.5))
    assert index.idf("bird") > index.idf("cat") > index.idf("the") > 0
    s = index.scores("cat")
    assert s[2] > s[0] > 0 and s[2] < 3 * s[0] and s[1] == 0
    assert [i for i, _ in index.search("bird the", 4)][0] == 3
    assert index.search("unknown", 3) == [] and words("Snell's LAW") == ["snell", "s", "law"]


def test_fuse_formula_and_ties():
    assert fuse([[0, 1, 2], [1, 2, 3]]) == [1, 2, 0, 3]
    assert fuse([[5, 6], [6, 5]]) == [5, 6]  # a tie keeps the first seen
    assert fuse([[0, 1], [1, 0]], weights=[1.0, 0.1]) == [0, 1]
    assert fuse([[0, 1, 2]], top=2) == [0, 1]


def embed(texts):
    out = np.array([[t.count("a") + 1.0, t.count("b") + 1.0] for t in texts])
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def test_store_filters_inside_the_search_and_deletes_by_document():
    store = Store(embed)
    store.add([Chunk("x", 0, 3, "aaa", {"lang": "en"}), Chunk("y", 0, 3, "aab", {"lang": "fr"}),
               Chunk("y", 3, 6, "bbb", {"lang": "fr"})])
    assert [c.doc_id for c in store.search("aaa", 1, "dense")] == ["x"]
    assert [c.doc_id for c in store.search("aaa", 1, "dense", {"lang": "fr"})] == ["y"]
    assert store.search("aaa", 3, "lexical", {"subject": "x"}) == []
    assert len(store.search("aab bbb", 3, "hybrid")) == 3
    assert store.delete("y") == 2 and len(store) == 1 and store.vectors.shape == (1, 2)
    assert [c.text for c in store.search("bbb", 3, "lexical")] == []
    with pytest.raises(ValueError):
        store.search("aaa", 1, "fuzzy")
