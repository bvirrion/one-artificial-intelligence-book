"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives from the outputs are recomputed; the figure data is
checked against the outputs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/07-indexing-documents.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/07-indexing-documents"

CLAIMS = [
    ("The documents are the 1\\,353 chapters", "s01_documents", "1353 documents"),
    ("8.1 million characters of our own text", "s01_documents", "8,105,615 characters"),
    ("ends with the words \\texttt{The short-sight}", "s02_fixed", "The short-sight'"),
    ("holds the whole answer for 0.155 of them and part of it for 0.263", "s02_fixed",
     "whole: 0.155"),
    ("holds the whole answer for 0.155 of them and part of it for 0.263", "s02_fixed",
     "part of it: 0.263"),
    ("from 0.005 at 100 characters to 0.627 at 3\\,200", "s03_size",
     "   100   81706   0.005   0.105            257"),
    ("from 0.005 at 100 characters to 0.627 at 3\\,200", "s03_size",
     "  3200    3219   0.627   0.657           7353"),
    ("With 200 characters of overlap, recall at 5 is 0.193 against 0.155, and the index stores "
     "1.95 times the corpus", "s04_overlap", "     200   39850   0.193   0.302             1.95"),
    ("At 300 it is down to 0.163 with 3.82 times the text", "s04_overlap",
     "     300   77668   0.163   0.245             3.82"),
    ("leave 121 of the 400 answers whole in no chunk", "s05_boundaries",
     "  anywhere   400   20935   387   0.155   0.263    121"),
    ("recall at 5 goes from 0.155 to 0.228", "s05_boundaries",
     " paragraph   400   28484   283   0.228   0.228      0"),
    ("0.305 to 0.328 at 800", "s05_boundaries", " paragraph   800   14076   574   0.328"),
    ("0.480 to 0.510 at 1\\,600", "s05_boundaries", " paragraph  1600    6423  1260   0.510"),
    ("on the 51 physics questions, recall at 5 goes from 0.353 to 0.412", "s06_metadata",
     "filter None: recall at 5 0.353"),
    ("on the 51 physics questions, recall at 5 goes from 0.353 to 0.412", "s06_metadata",
     "filter {'domain': 'physics'}: recall at 5 0.412"),
    ("the prompt goes out with \\texttt{Sources: (none)}", "s06_metadata", "Sources:\n(none)"),
    ("Unfiltered, 0.86 of the five slots", "s11_languages", "translations per top 5 0.86"),
    ("111 of the 473 questions get two or more", "s11_languages", "312, 50, 111"),
    ("Counting shared words gets 0.195", "s07_bm25", "shared words                 0.195"),
    ("$k_1 = 1.2$ and $b = 0.75$ gets 0.328", "s07_bm25", "BM25 k1 1.2 b 0.75           0.328"),
    ("and gets 0.290", "s07_bm25", "BM25 k1 0.0 b 0.75           0.290"),
    ("0.330 with $b = 0$", "s07_bm25", "BM25 k1 1.2 b 0.00           0.330"),
    ("\\texttt{the} is worth 0.029 and \\texttt{snell} 6.749", "s07_bm25",
     "idf of 'the' 0.029, of 'refraction' 6.582, of 'snell' 6.749"),
    ("The word vectors find 0.120 of the answers", "s08_dense",
     "dense, word vectors, a = 0.001       0.120"),
    ("They know 0.927 of the questions' words", "s08_dense", "vectors know: 0.927"),
    ("the two lists get 0.242", "s09_fusion", "fused, k = 60, dense weight 1.0      0.242"),
    ("A smaller $k$, 10, gives 0.278", "s09_fusion", "fused, k = 10, dense weight 1.0      0.278"),
    ("at 0.1 the fusion gets 0.335", "s09_fusion", "fused, k = 60, dense weight 0.1      0.335"),
    ("BM25 alone finds 94 answers the word vectors miss; they find 11 that it misses; 37 both "
     "find; and the fused list finds 15", "s09_fusion",
     "{'lexical only': 94, 'dense only': 11, 'both': 37, 'fused only': 15}"),
    ("the store holds 14\\,089 chunks", "s10_update", "edit added             14089 chunks"),
    ("holds the old $41.8^\\circ$ first and the new $38.1^\\circ$ third", "s10_update",
     "top 5: old 41.8, other chapter, new 38.1, -, -"),
    ("leaves only the new angle, second behind a chapter of another book", "s10_update",
     "top 5: other chapter, new 38.1, -, other chapter, other chapter"),
    ("leaves only the new angle", "s10_update", "26 deleted, re-added   14076 chunks"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert 400 * (0.263 - 0.155) == pytest.approx(43.2) and "for 43 of the 400" in TEX
    assert 14089 - 14076 == 13 and 2 * 13 == 26 and "the 13 old and the 13 just added" in TEX
    assert round(0.228 - 0.155, 3) == 0.073 and "gain seven points at 400 characters" in TEX
    assert round(0.328 - 0.290, 3) == 0.038 and "Term frequency adds the last four points" in TEX
    assert round(0.412 - 0.353, 2) == 0.06 and "a domain filter worth six points" in TEX
    assert 1 / 61 + 1 / 110 < 2 / 70 and "rank fiftieth loses to a chunk both rank tenth" in TEX


def test_figure_data():
    size = {int(r["size"]): r for r in csv.DictReader((FIG / "size.csv").open())}
    assert all(float(r["fused"]) < float(r["lexical"]) for s, r in size.items() if s > 100)
    assert max(float(v) for k, v in size[100].items() if k in ("lexical", "dense", "fused")) * 400 <= 3.01
    assert "below BM25 at every size but the smallest" in TEX
    assert size[400]["lexical"] == "0.155" and size[3200]["lexical"] == "0.627"
    assert all(float(r["dense"]) < float(r["fused"]) for r in size.values())
    over = {int(r["overlap"]): r for r in csv.DictReader((FIG / "overlap.csv").open())}
    assert max(over, key=lambda o: float(over[o]["whole"])) == 250
    assert over[350]["stored"] == "7.56" and "to 7.56 times the corpus at 350" in TEX
    assert over[200]["whole"] == "0.193" and over[300]["stored"] == "3.82"
