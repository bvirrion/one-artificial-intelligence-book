"""Every number in chapter 8's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the arithmetic of the weekend problem is recomputed. The scripts
that load CROSS or rerun the rewrites take a minute or more and are reference tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/08-reranking-and-query-rewriting.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def test_ex1_ex2():
    out = run("ex1_mrr.py")
    assert "ranks [1, 3, 0, 14, 2]: MRR 0.3810, recall at 5 0.60" in out
    for depth, mrr in ((" 5", "0.326"), ("20", "0.489"), ("50", "0.611")):
        assert f"a perfect second stage on the top {depth}: MRR {mrr}" in out
    assert round((1 + 1 / 3 + 1 / 14 + 1 / 2) / 5, 4) == 0.3810 and "$1.9048 / 5 = 0.3810$" in SOL
    out = run("ex2_rank.py")
    assert "bm25, log rank, shared, shared idf, bigrams, log length MRR 0.228" in out
    assert "shared, shared idf, bigrams, log length              MRR 0.207" in out
    assert "bm25                                                 MRR 0.229" in out


def test_ex4_ex5():
    out = run("ex4_prior.py")
    for line in ("without the prior, random split  : MRR 0.237",
                 "without the prior, test documents: MRR 0.228",
                 "with    the prior, random split  : MRR 0.218",
                 "with    the prior, test documents: MRR 0.131"):
        assert line in out
    assert "0.237 on the random split and 0.228 on the test documents; with it, 0.218 and 0.131" in SOL
    out = run("ex5_power.py")
    assert "standard error 0.0227, spread of one question's difference 0.313" in out
    assert "smallest lift 190 questions detect (power 0.8): 0.064" in out
    for d, n in (("0.01", "7,688"), ("0.02", "1,922"), ("0.05", "308")):
        assert f"questions to detect {d} with power 0.8: {n}" in out
    assert "7\\,688 questions, two points 1\\,922, five points 308" in SOL


@pytest.mark.reference
def test_ex3_ex7():
    out = run("ex3_depth.py")
    for line in ("depth  5: MRR BM25 0.208, CROSS 0.191, fused 0.207",
                 "depth 10: MRR BM25 0.221, CROSS 0.188, fused 0.214",
                 "depth 20: MRR BM25 0.226, CROSS 0.145, fused 0.229"):
        assert line in out
    out = run("ex7_task.py")
    for line in ("train documents, others from same document  : right 0.633",
                 "train documents, others from other documents: right 0.665",
                 "val   documents, others from same document  : right 0.422",
                 "val   documents, others from other documents: right 0.480"):
        assert line in out


@pytest.mark.reference
def test_ex6_ex8():
    out = run("ex6_feedback.py")
    assert "as asked: tune 0.241  test 0.249" in out
    assert "chosen on tune: k 1, n 10; test 0.258 against 0.249" in out
    assert "k 10 n 10: tune 0.226  test 0.234" in out
    out = run("ex8_flag.py")
    assert "lost             119 rewrites, flagged  101 (0.849)" in out
    assert "kept or gained   207 rewrites, flagged  100 (0.483)" in out


def test_problem_arithmetic():
    assert round(154.2 / 0.4, 1) == 385.5 and round(154.2 / 4.8, 1) == 32.1
    assert "$154.2 / 0.4 = 385.5$" in SOL and "$154.2 / 4.8 = 32.1$" in SOL
    assert round(0.421 - 0.326, 3) == 0.095 and round(73.6 - 34.6, 1) == 39.0
    assert round(0.489 - 0.421, 3) == 0.068 and round(10 * 6.8 / (147.5 - 73.6), 1) == 0.9
    assert -4.1 * 20 == -82 and round(0.4 * 20) == 8
    assert round((0.048 + 0.041) / (2 * 1.959964), 4) == 0.0227
    assert round(0.0227 * math.sqrt(190), 3) == 0.313
    assert round(36.1 / 20, 1) == 1.8 and "about 1.8 paragraphs" in SOL


@pytest.mark.reference
def test_problem():
    out = run("pb_worth.py")
    for line in ("depth  5: answers inside 0.326", "depth 50: answers inside 0.611",
                 "estimate : +0.4 points,   385.5 ms a point",
                 "upper end: +4.8 points,    32.1 ms a point",
                 "questions the held-out documents can give: 537; smallest lift they detect "
                 "0.038; 190 detect 0.064",
                 "feedback fused, recall at 5 minus as asked, 2000 questions: "
                 "0.013 [0.004, 0.022], p 0.005"):
        assert line in out, line
    assert "537 questions" in SOL and "0.013 [0.004, 0.022] on 2\\,000 questions" in SOL
