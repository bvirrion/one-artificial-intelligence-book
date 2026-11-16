"""What ch. 18 relies on, checked in CI on small hand-made inputs: the generated queries
and judgements follow their rules; the index, tf-idf and BM25 match hand computations and
lab.rag.BM25Index; BM25 saturates; the edit distance and the corrector; MRR and nDCG; and
the vectorised rank fusion agrees with lab.rag.fuse."""
import ast
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from lab.rag import BM25Index, fuse
from lab.rankmetrics import ndcg_at_k

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import searchshop  # noqa: E402  (the helper lives beside the steps)


def functions(step, names, space):
    """The named functions of a step, defined in `space`, without running the step."""
    tree = ast.parse((HERE / "steps" / f"{step}.py").read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=keep, type_ignores=[]), step, "exec"), space)
    return space


DOCS = ["red wireless headphones", "headphones headphones headphones cable",
        "blue kettle", "wireless charger and cable for headphones"]


def small_index(docs):
    space = {"re": re, "np": np}
    functions("s02_index", {"terms"}, space)
    postings, length = {}, np.zeros(len(docs))
    for d, text in enumerate(docs):
        words = space["terms"](text)
        length[d] = len(words)
        for t, tf in Counter(words).items():
            postings.setdefault(t, {})[d] = tf
    space |= {"postings": postings, "length": length, "N": len(docs),
              "df": {t: len(p) for t, p in postings.items()}}
    return space


def test_catalogue_queries_and_grades():
    items = searchshop.catalogue()
    qs = searchshop.queries(items, 40, seed=5)
    assert [q.kind for q in qs[:4]] == list(searchshop.KINDS)
    g = searchshop.judgements(items, qs)
    for r, q in enumerate(qs):
        assert g[r, q.target] == 3  # the item a query was made from is always exact
        if q.kind == "model":
            assert q.fields == {"model": items[q.target].model}
        else:
            assert "type" in q.fields and (g[r] == 2).sum() >= 1 or (g[r] == 3).sum() >= 1
    assert set(np.unique(g)) <= {0, 1, 2, 3}


def test_bm25_and_tfidf_by_hand():
    s = small_index(DOCS)
    functions("s04_tfidf", {"tfidf"}, s)
    functions("s05_bm25", {"bm25"}, s)
    assert s["df"]["headphones"] == 3 and s["postings"]["headphones"] == {0: 1, 1: 3, 3: 1}
    t = s["tfidf"]("kettle")
    assert t[2] == pytest.approx(math.log(4)) and t[[0, 1, 3]].tolist() == [0, 0, 0]
    check = BM25Index(k1=1.2, b=0.75).build(DOCS)
    for q in ("wireless headphones", "cable", "blue kettle", "nothing here"):
        assert np.allclose(s["bm25"](q), check.scores(q))
    idf = math.log(1 + (4 - 1 + 0.5) / 1.5)
    norm = 1.2 * (1 - 0.75 + 0.75 * 2 / s["length"].mean())
    assert s["bm25"]("kettle")[2] == pytest.approx(idf * 2.2 / (1 + norm))


def test_saturation():
    s = small_index(["x " * n + "y" for n in range(1, 40)])
    functions("s05_bm25", {"bm25"}, s)
    sc = s["bm25"]("x", k1=1.2, b=0.0)
    idf = math.log(1 + (39 - 39 + 0.5) / 39.5)
    assert np.all(np.diff(sc) > 0) and sc.max() < 2.2 * idf


def test_distance_and_correction():
    s = small_index(DOCS)
    functions("s07_spelling", {"distance", "correct"}, s)
    d = s["distance"]
    assert d("kitten", "sitting") == 3 and d("", "abc") == 3 and d("same", "same") == 0
    assert d("headfones", "headphones") == 2
    s["vocab"] = [t for t in s["postings"] if t.isalpha()]
    assert s["correct"]("wirelss headphonse") == "wireless headphones"
    assert s["correct"]("xyzzyq kettle") == "xyzzyq kettle"  # nothing within two edits


def test_judge_mrr_and_ndcg():
    grade = np.array([[0, 3, 2, 0], [3, 0, 0, 0]])
    space = {"np": np, "ndcg_at_k": ndcg_at_k, "grade": grade}
    tree = ast.parse((HERE / "steps" / "s04_tfidf.py").read_text(encoding="utf8"))
    judge = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "judge")
    exec(compile(ast.Module(body=[judge], type_ignores=[]), "s04", "exec"), space)
    scores = np.array([[0.9, 0.5, 0.1, 0.0], [1.0, 0.0, 0.0, 0.0]])
    mrr, nd = space["judge"](scores, grade)
    assert mrr == pytest.approx((1 / 2 + 1) / 2)
    first = (7 / math.log2(3) + 3 / math.log2(4)) / (7 + 3 / math.log2(3))
    assert nd == pytest.approx((first + 1) / 2)


def test_rank_fusion_matches_lab():
    space = {"np": np}
    functions("s11_hybrid", {"ranks", "rrf", "minmax"}, space)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(3, 30)), rng.normal(size=(3, 30))
    fused = space["rrf"](a, b)
    for r in range(3):
        lists = [list(np.argsort(-s[r], kind="stable")) for s in (a, b)]
        expect = {i: sum(1 / (60 + 1 + lst.index(i)) for lst in lists) for i in range(30)}
        assert np.allclose(fused[r], [expect[i] for i in range(30)])
        lab = fuse(lists, k=60)  # the same scores, so the same order up to ties
        assert np.allclose(sorted(fused[r], reverse=True), [expect[i] for i in lab])
    m = space["minmax"](a)
    assert np.allclose(m.min(1), 0) and np.allclose(m.max(1), 1)
