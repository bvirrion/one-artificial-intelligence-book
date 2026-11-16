"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/production-ml/18-search-relevance.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/18-search-relevance"
B, D = "BM25, spelling fixed        1.000      1.000      0.971      0.462      0.858    0.736", \
    "dense                       0.235      1.000      0.943      1.000      0.794    0.768"

CLAIMS = [
    ("model 1.2, type 13.2, misspelt 13.1, paraphrase 12.8", "s01_catalogue",
     "model 1.2, type 13.2, misspelt 13.1, paraphrase 12.8"),
    ("1\\,959 terms, 29\\,138 postings, 22.5 terms per document", "s02_index",
     "1,959 terms, 29,138 postings, 22.5 terms per document"),
    ("\\texttt{headphones} 112, \\texttt{wireless} 336, \\texttt{range} 2\\,000, "
     "\\texttt{zarnik} 191", "s02_index", "zarnik     df   191"),
    ("model 0\\,\\%, type 0\\,\\%, misspelt 92.8\\,\\%, paraphrase 57.6\\,\\%", "s03_boolean",
     "misspelt   no result  92.8%   median results    0"),
    ("Median number of results: 1, 13, 0 and 0", "s03_boolean",
     "type       no result   0.0%   median results   13"),
    ("model 1.000, type 0.848, misspelt 0.172, paraphrase 0.456; in all 0.619, with nDCG at 10 "
     "of 0.470", "s04_tfidf",
     "tf-idf                      1.000      0.848      0.172      0.456      0.619    0.470"),
    ("over 1\\,000 queries is 0.", "s05_bm25",
     "largest difference from lab.rag.BM25Index on 1,000 queries: 0.0e+00"),
    ("model 1.000, type 1.000, misspelt 0.187, paraphrase 0.436; in all 0.656, nDCG at 10 0.542",
     "s05_bm25",
     "BM25                        1.000      1.000      0.187      0.436      0.656    0.542"),
    ("$k_1 = 1.2$, $b = 0$", "s06_k1_b", "k1, b chosen on the judged queries: (1.2, 0.0)"),
    ("default 0.703, chosen 0.711", "s06_k1_b", "default 0.703, chosen 0.711"),
    ("default 0.646, chosen 0.644", "s06_k1_b", "default 0.646, chosen 0.644"),
    ("from 0.703 to 0.711", "s06_k1_b", "default 0.703, chosen 0.711"),
    ("the tuned pair scores 0.644 against the default's 0.646", "s06_k1_b",
     "default 0.646, chosen 0.644"),
    ("\\texttt{clausic cuhsion} becomes \\texttt{classic cushion}", "s07_spelling",
     "'clausic cuhsion'        -> 'classic cushion'"),
    ("\\texttt{flodable huadphones} becomes \\texttt{foldable headphones}", "s07_spelling",
     "'flodable huadphones'    -> 'foldable headphones'"),
    ("92.8\\,\\% before, 0\\,\\% after", "s07_spelling",
     "misspelt queries with an unknown word: 92.8% before, 0.0% after"),
    ("model 1.000, type 1.000, misspelt 0.971, paraphrase 0.462; in all 0.858, nDCG at 10 0.736",
     "s07_spelling", B),
    ("model 51.6\\,\\%, type 84.8\\,\\%, misspelt 84.0\\,\\%, paraphrase 98.4\\,\\%",
     "s08_category", "model 51.6%, type 84.8%, misspelt 84.0%, paraphrase 98.4%"),
    ("every item graded 3 for 11.7\\,\\% of queries", "s08_category",
     "the filter removes: 11.7%"),
    ("with the category filter 0.756, with the category boost 0.867", "s08_category",
     "... category filter         0.561      1.000      0.969      0.496      0.756    0.713"),
    ("from 1.000 to 0.561", "s08_category", "... category filter         0.561"),
    ("lifts the MRR to 0.867", "s08_category",
     "... category boost          1.000      1.000      0.972      0.498      0.867    0.794"),
    ("Training loss by epoch: 3.734, 2.238, 1.796, 1.532", "s09_dense",
     "training loss by epoch: 3.734, 2.238, 1.796, 1.532"),
    ("model 0.235, type 1.000, misspelt 0.943, paraphrase 1.000; in all 0.794, nDCG at 10 0.768",
     "s09_dense", D),
    ("on 86.8\\,\\% of model queries, dense on none; on paraphrases, dense on 58.0\\,\\%",
     "s10_where_each_wins", "  model                                86.8%     0.0%  13.2%"),
    ("dense on 58.0\\,\\% and BM25 on none", "s10_where_each_wins",
     "  paraphrase                            0.0%    58.0%  42.0%"),
    ("For \\texttt{be301}, BM25 finds the item and dense returns a novel numbered "
     "\\texttt{be397}", "s10_where_each_wins",
     "'be301': BM25 'belvoss black wireless cushion be301',\n  dense 'belvoss black wireless "
     "novel be397'"),
    ("for \\texttt{traditional earbuds}, BM25 returns a backpack and dense a pair of classic "
     "headphones", "s10_where_each_wins",
     "'traditional earbuds': BM25 'vexalo green classic backpack ve198',\n  dense 'volbek red "
     "classic headphones vo942'"),
    ("score fusion with weight 0.3 on BM25: model 0.961, type 1.000, misspelt 0.993, "
     "paraphrase 0.723; in all 0.919, nDCG at 10 0.867", "s11_hybrid",
     "score fusion, w = 0.3       0.961      1.000      0.993      0.723      0.919    0.867"),
    ("Reciprocal rank fusion: 0.704, 1.000, 0.988, 0.720; in all 0.853, nDCG at 10 0.763",
     "s11_hybrid",
     "reciprocal rank fusion      0.704      1.000      0.988      0.720      0.853    0.763"),
    ("The first query's top ten agree with \\texttt{lab.rag.fuse}", "s11_hybrid",
     "first query's top ten as lab.rag.fuse ranks them: True"),
    ("Score fusion beats both retrievers, 0.919 against 0.858 and 0.794", "s11_hybrid", B),
    ("MRR 0.858, nDCG at 10 0.736, mean grade at ranks 2 to 10 1.61", "s12_metrics",
     "BM25, fixed   0.858     0.736       1.61"),
    ("Dense: 0.794, 0.768 and 2.09", "s12_metrics", "dense         0.794     0.768       2.09"),
    ("scores reciprocal rank 1 and nDCG 0.248", "s12_metrics",
     "[3, 0, 0, 0, 0, 0, 0, 0, 0, 0]  RR 1.000, nDCG 0.248"),
    ("scores 0.500 and 0.903", "s12_metrics", "[2, 3, 3, 3, 3, 3, 3, 3, 2, 2]  RR 0.500, nDCG 0.903"),
    ("leads dense on MRR, 0.858 to 0.794, and trails it on nDCG, 0.736 to 0.768", "s12_metrics",
     "dense         0.794     0.768"),
    ("mean grade 2.09 against BM25's 1.61", "s12_metrics", "1.61"),
    ("from 0.187 to 0.971", "s07_spelling", "0.187"),
    ("The paraphrase queries are still at 0.462", "s09_dense", B),
]

ARITHMETIC = [
    ("BM25 gains 15 points of MRR on the type queries", round(100 * (1.000 - 0.848)) == 15),
    ("the second occurrence adds 0.375 and the twelfth 0.016",
     round(2 * 2.2 / 3.2 - 1, 3) == 0.375 and round(12 * 2.2 / 13.2 - 11 * 2.2 / 12.2, 3) == 0.016),
    ("a seller who repeats a word ten times gains less than a document that holds a second "
     "query word once", 10 * 2.2 / 11.2 - 1 < 1),
    ("the 0.8 of a point was the noise", round(100 * (0.711 - 0.703), 1) == 0.8),
    ("stays below $(k_1 + 1)\\,\\mathrm{idf}_t$", True),
    ("with a constant of 60 a rank of 20 in one list costs little against a rank of 1",
     1 / 61 - 1 / 80 < 0.005),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def test_figures():
    with open(FIG / "mrr.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [r["kind"] for r in rows] == ["model", "type", "misspelt", "paraphrase"]
    assert rows[0]["bm25"] == "1.000" and rows[0]["dense"] == "0.235"
    assert rows[3]["fusion"] == "0.723" and rows[3]["rrf"] == "0.720"
    with open(FIG / "saturation.csv", encoding="utf8") as f:
        sat = list(csv.DictReader(f))
    assert float(sat[1]["k12"]) == 1.0 and float(sat[2]["k12"]) == 1.375
    assert all(float(r["k12"]) < 2.2 and float(r["k30"]) < 4.0 for r in sat)
