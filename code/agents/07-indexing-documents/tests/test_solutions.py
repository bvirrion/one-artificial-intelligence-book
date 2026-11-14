"""Every number in chapter 7's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the arithmetic of the weekend problem is recomputed. The problem's
script, 20 seconds, is a reference test."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/07-indexing-documents.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def test_ex1():
    out = run("ex1_split.py")
    assert "answer length: mean 159, from 62 to 296 characters" in out
    for line in ("size   400: predicted 158.6 split, measured 121; past the first window 334: "
                 "predicted 132.2, measured 121",
                 "size   800: predicted  79.3 split, measured 61; past the first window 316: "
                 "predicted  63.0, measured 61",
                 "size  1600: predicted  39.6 split, measured 27; past the first window 262: "
                 "predicted  26.4, measured 27"):
        assert line in out
    assert 400 - 334 == 66 and "66 answers end inside the first 400 characters" in SOL
    assert "132.2, 63.0 and 26.4, against 121, 61 and 27" in SOL


def test_ex2_ex3():
    out = run("ex2_idf.py")
    assert "in  14076 chunks: BM25 idf  0.000036, without the 1  -10.2454" in out
    assert "in   7038 chunks: BM25 idf  0.693147, without the 1    0.0000" in out
    assert "in  13000 chunks: BM25 idf  0.079554, without the 1   -2.4913" in out
    assert "0.000036, and the form without the 1 is $\\log(0.5 / 14\\,076.5)$, $-10.2454$" in SOL
    out = run("ex3_rrf.py")
    assert "k = 60: X 0.0164, A 0.0161, B 0.0164, C 0.0161, Y 0.0317; fuse() ranks Y X B A C" in out
    assert "k =  0: X 1.0000, A 0.5000, B 1.0000, C 0.5000, Y 0.6667; fuse() ranks X B Y A C" in out


def test_ex4():
    out = run("ex4_half.py")
    assert "chosen on tune: k 10, weight 0.2; tune 0.355, test 0.325; lexical alone on test 0.315" in out
    assert "k 60 dense weight 0.10: tune 0.340  test 0.330" in out
    assert "at 0.355" in SOL and "it scores 0.325, against 0.315 for BM25 alone" in SOL
    assert round((0.325 - 0.315) * 200) == 2 and "two questions of 200" in SOL


def test_ex5_ex6():
    out = run("ex5_guard.py")
    assert "{'domain': 'physics'}: 5 chunks" in out
    assert "KeyError: \"no chunk has the metadata ['subject']; known: ['domain', 'level']\"" in out
    assert "{'domain': 'phyiscs'}: LookupError" in out
    out = run("ex6_collapse.py")
    assert "unfiltered         asked: in English 0.998, any language 0.998; distinct per top 5 4.11" in out
    assert "English only       asked: in English 0.998, any language 0.998; distinct per top 5 4.99" in out
    assert "one per paragraph  asked: in English 0.996, any language 0.998; distinct per top 5 4.99" in out
    assert round(0.998 * 473) - round(0.996 * 473) == 1 and "one question in 473" in SOL


def test_ex7_ex8():
    out = run("ex7_middle.py")
    for row in ("  anywhere   400   0.245    133", " paragraph   400   0.330     25",
                "  anywhere   800   0.400     57", " paragraph   800   0.440      0"):
        assert row in out
    assert "0.245 at 400 characters with 133 answers split" in SOL
    out = run("ex8_reembed.py")
    for row in ("anywhere   new first paragraph       1110 of  1110 chunks new (1.000)",
                "anywhere   sentence added mid-way     610 of  1110 chunks new (0.550)",
                "paragraph  new first paragraph        224 of  1405 chunks new (0.159)",
                "paragraph  sentence added mid-way     231 of  1375 chunks new (0.168)"):
        assert row in out
    assert "change 224 of 1\\,405 chunks and 231 of 1\\,375" in SOL


def test_problem_arithmetic():
    assert round(400 / 104, 2) == 3.85 and "$400 / 104 = 3.85$" in SOL
    assert 20935 * 100 * 4 == 8_374_000 and "8\\,374\\,000$ bytes" in SOL
    assert round(20_935_000 * 768 * 4 / 1e9, 1) == 64.3 and "64.3\\,GB" in SOL
    assert round(21e6 * 768 * 4 / 1e9, 1) == 64.5 and "64.5\\,GB" in SOL
    assert round(1.95 * 8.105615, 1) == 15.8 and "about 15.8\\,MB" in SOL
    assert round(752 / 381.7, 1) == 2.0 and round(1414 / 708.9, 1) == 2.0
    assert 1 / 61 == pytest.approx(0.0164, abs=5e-5) and 2 / 63 == pytest.approx(0.0317, abs=5e-5)


@pytest.mark.reference
def test_problem():
    out = run("pb_sizing.py")
    for line in ("overlap   0: predicted  158.6, counted  121",
                 "overlap 200: predicted   19.9, counted   15",
                 "overlap 300: predicted    0.0, counted    0",
                 "   1600   708.9  0.480          1  0.233          2  0.325          5  0.480",
                 "   3200  1279.3  0.627          0  0.000          1  0.323          3  0.545",
                 "    800   381.7  0.305          2  0.193          5  0.305         10  0.395",
                 "size   400:  20935 chunks, vectors    8.4, text   8.1, postings   16.7",
                 "size  3200:   3219 chunks, vectors    1.3, text   8.1, postings   10.7"):
        assert line in out, line
    assert "158.6, 131.7, 82.6, 19.9 and 0.0" in SOL and "121, 106, 64, 15 and 0" in SOL
    assert "0.015, 0.092, 0.207, 0.305, 0.325 and 0.323" in SOL
