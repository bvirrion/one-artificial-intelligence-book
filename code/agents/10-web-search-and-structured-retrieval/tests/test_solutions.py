"""Every number in chapter 10's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the arithmetic of the weekend problem is recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/10-web-search-and-structured-retrieval.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def test_ex1_ex2():
    out = run("ex1_coverage.py")
    assert "[(0, 6), (1, 19), (2, 23), (3, 30), (4, 23), (5, 16), (6, 3)]" in out
    assert "[(1, 157), (2, 176), (3, 205), (4, 153), (5, 98), (6, 11)]" in out
    assert "157 have one publisher" in SOL
    out = run("ex2_dated.py")
    for line in ("weighted vote: right today 0.273, on the newest cited date 0.920",
                 "majority     : right today 0.333, on the newest cited date 0.630",
                 "newest page  : right today 0.412, on the newest cited date 0.757",
                 "{0: 92, 1: 44, 2: 64, 3: 56"):
        assert line in out, line
    for n in ("0.273", "0.920", "0.333", "0.630", "0.412", "0.757", "for 92 questions"):
        assert n in SOL, n


def test_ex3_ex4_ex5():
    out = run("ex3_ties.py")
    assert "400 questions: 42 ties; right with ties broken by rank 0.890, by quality 0.920" in out
    out = run("ex4_merged.py")
    assert "pages dropped as same text: 532; from an independent publisher: 16" in out
    assert "drops 532 pages, and 16 of them" in SOL
    out = run("ex5_calibration.py")
    for line in (" 10 known answers: Quick Facts 0.667 (4 values), groups 5, right 0.953",
                 " 25 known answers: Quick Facts 0.700 (8 values), groups 5, right 0.958",
                 "150 known answers: Quick Facts 0.700 (68 values), groups 5, right 0.953"):
        assert line in out, line


def test_ex6_ex7_ex8():
    out = run("ex6_fanout.py")
    assert "[('Palo Textiles', 4), ('Unru Optics', 2), ('Venri Foods', 4)]" in out
    assert "with only the current chief executive: 10376" in out
    out = run("ex7_planted.py")
    assert "majority of 10            : flipped by 4 planted pages" in out
    assert out.count("flipped by none of the 30 planted pages") == 2
    assert "['Valley Herald', 'Northgate Gazette', 'Old Ledger']" in out
    out = run("ex8_stale_table.py")
    assert "fixed   : 201 questions, catalogue of 2024 1.000, web 0.960" in out
    assert "changing: 202 questions, catalogue of 2024 0.361, web 0.287" in out


def test_problem():
    out = run("pb_copying.py")
    assert "two possible answers 0.784; wrong answers all different 0.847" in out
    assert round(0.7**3 + 3 * 0.7**2 * 0.3, 3) == 0.784
    assert round(0.784 + 3 * 0.7 * 0.09 / 3, 3) == 0.847
    weights = dict(re.findall(r"^  (.+?)\s+quality [\d.]+  weight ([\d.]+)", out, re.M))
    assert weights == {"Fact Mirror": "0.85", "Northgate Gazette": "3.04", "Old Ledger": "3.18",
                       "Town Notes": "2.05", "Valley Herald": "3.06"}
    assert 3.04 > 2.05 + 0.85 and round(3.06 + 3.04 + 3.18, 2) == 9.28
    for line in ("majority, copies count: model 0.828", "one vote a group      : model 0.941",
                 "weighted, a group     : model 0.960", "weighed as 0.836: weighted, a group 0.960",
                 "weighed as 0.936: weighted, a group 0.962"):
        assert line in out, line
    assert round(100 * (0.941 - 0.828)) == 11 and round(100 * (0.960 - 0.941)) == 2
    assert math.isclose(math.log(0.5 / 0.5), 0.0)
