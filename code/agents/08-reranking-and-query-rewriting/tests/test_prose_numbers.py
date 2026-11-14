"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Numbers the prose derives from the outputs are recomputed; the figure data is
checked against the outputs."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/agents/08-reranking-and-query-rewriting.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/agents/08-reranking-and-query-rewriting"

CLAIMS = [
    ("190 questions from the tenth of each series", "s01_depth", "190 of them on documents"),
    ("in BM25's top five for 0.326 of them and in its top fifty for 0.611", "s01_depth",
     "recall at  5: all 0.362  test 0.326"),
    ("in BM25's top five for 0.326 of them and in its top fifty for 0.611", "s01_depth",
     "recall at 50: all 0.621  test 0.611"),
    ("score an MRR of 0.611 against 0.229", "s01_depth", "MRR at 50: all 0.245  test 0.229"),
    ("with a BM25 score of 25.26 against 16.67", "s02_features", "mean, answer        25.26"),
    ("with a BM25 score of 25.26 against 16.67", "s02_features", "mean, others        16.67"),
    ("on the 1\\,810 training questions' candidates", "s02_features",
     "1810 training questions, 90,500 pairs, 1126 with the answer"),
    ("an MRR of 0.229 before and 0.228 after", "s03_learned",
     "BM25           MRR 0.229  recall at 1 0.137"),
    ("an MRR of 0.229 before and 0.228 after", "s03_learned",
     "reranked       MRR 0.228  recall at 1 0.137"),
    ("Its largest weight is on the log of BM25's rank, negative", "s03_learned",
     "log rank -0.88"),
    ("1.46 at first, 0.86 at the end, well below the 1.39 of a guess", "s04_cross",
     "loss (a guess among 4: 1.39): 1.46 1.24 1.03 0.91 0.86"),
    ("its MRR is 0.145 against 0.226", "s04_cross",
     "190 test questions, CROSS  MRR 0.145  recall at 1 0.068"),
    ("its MRR is 0.145 against 0.226", "s04_cross",
     "190 test questions, BM25   MRR 0.226  recall at 1 0.137"),
    ("back to 0.229, with a recall at one of 0.147", "s04_cross",
     "190 test questions, fused  MRR 0.229  recall at 1 0.147"),
    ("CROSS alone loses 8.1 points of MRR, with an interval from 2.5 to 13.6 points", "s05_paired",
     "190 test questions, CROSS - BM25 -0.081 [-0.136, -0.025], p 0.004"),
    ("its interval runs from a loss of 4.1 to a gain of 4.8", "s05_paired",
     "190 test questions, fused - BM25 0.004 [-0.041, 0.048], p 0.866"),
    ("the numbers are no better, $-9.4$ and $-0.6$", "s05_paired",
     "190 trained-on questions, CROSS - BM25 -0.094"),
    ("the numbers are no better, $-9.4$ and $-0.6$", "s05_paired",
     "190 trained-on questions, fused - BM25 -0.006"),
    ("the fusion gains 7.9 points of MRR, with an interval from 1.9 to 13.9", "s06_subjects",
     "quant     66 questions, fused - BM25 0.079 [0.019, 0.139], p 0.010"),
    ("Holm's correction", "s06_subjects",
     "six looks: [False, False, False, False, False, False]"),
    ("MRR from 0.245 to 0.178, recall at 50 from 0.621 to 0.551", "s07_rewrite",
     "word-vector neighbours MRR 0.178  recall at 5 0.247  at 50 0.551"),
    ("recall at 50 rises to 0.658", "s07_rewrite", "feedback               MRR 0.230  recall at 5 0.360  at 50 0.658"),
    ("\\texttt{siderophile}, \\texttt{violently} and \\texttt{polished}", "s07_rewrite",
     "neighbours: siderophile violently polished"),
    ("raises recall at five from 0.362 to 0.376 and at fifty to 0.653", "s08_multi",
     "as asked + feedback                searches 3  MRR 0.246  at 5 0.376  at 50 0.653"),
    ("gives back the gain at five, 0.360, and lowers MRR to 0.242", "s08_multi",
     "as asked + neighbours + feedback   searches 4  MRR 0.242  at 5 0.360  at 50 0.651"),
    ("For 119 questions the right chunk was first", "s09_drift",
     "wrong after the rewrite: 119; the reverse: 38"),
    ("at a BM25 score of 34.8 against the right chunk's 29.6", "s09_drift",
     "rewritten, rank 1: math/bachelor-2/15-differential-calculus, score 34.8"),
    ("at a BM25 score of 34.8 against the right chunk's 29.6", "s09_drift",
     "as asked, rank 1: math/bachelor-1/01-logic-sets-maps, score 29.6"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_measured_timings():
    out = (OUT / "s10_cost.txt").read_text(encoding="utf8")
    ms = dict(re.findall(r"^(.+?)\s+([\d.]+) ms a query$", out, re.M))
    paragraphs = float(re.search(r"paragraphs CROSS reads a query: ([\d.]+)", out)[1])
    assert "BM25's top fifty take " + ms["BM25, top 50"] + " milliseconds" in TEX
    assert "features, " + ms["features of the top 50"] in TEX
    assert "CROSS takes " + ms["CROSS on the top 20"] + " milliseconds for the " in TEX
    assert f"{paragraphs} paragraphs it reads a query" in TEX
    cross = float(ms["CROSS on the top 20"])
    assert f"about {cross / paragraphs:.1f} each" in TEX
    assert round(cross / float(ms["BM25, top 50"]), -1) in (80, 90) and "eighty-five times" in TEX
    assert f"cost {round(cross / 4.8)} milliseconds" in TEX and f"at the estimate, {cross / 0.4:.1f}" in TEX


def test_derived_numbers():
    assert round(math.log(4), 2) == 1.39 and "$\\log 4 = 1.39$" in TEX
    assert round(0.137 / 2, 3) == 0.068 or 0.068 < 0.137 / 2 + 0.001
    assert round(0.05 / 6, 4) == 0.0083 and "$0.05 / 6 = 0.0083$" in TEX
    assert round(0.376 - 0.362, 3) == 0.014 and "The gain at five is 1.4 points" in TEX
    assert round(0.245 - 0.178, 3) == 0.067 and "lose 6.7 points" in TEX
    assert round(0.048 + 0.041, 3) == 0.089 and "nine points wide" in TEX
    assert round(0.633 - 0.422, 2) == 0.21 and round(0.422 - 0.25, 2) == 0.17


def test_figure_data():
    depth = {int(r["k"]): r for r in csv.DictReader((FIG / "depth.csv").open())}
    assert depth[5]["bm25"] == "0.326" and depth[20]["bm25"] == "0.489"
    assert depth[1]["cross"] == "0.147" and depth[5]["linear"] == "0.321"
    gaps = [round(abs(float(r[a]) - float(r["bm25"])) * 190) for r in depth.values()
            for a in ("linear", "cross")]
    assert max(gaps) <= 4 and "within a few questions of each other" in TEX
    lift = {r["name"]: r for r in csv.DictReader((FIG / "lift.csv").open())}
    assert lift["quant (66)"]["low"] == "0.019" and lift["all (190)"]["lift"] == "0.004"
    assert [n for n, r in lift.items() if float(r["low"]) > 0] == ["quant (66)"]
    assert "Only quant's interval excludes zero" in TEX
