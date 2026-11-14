"""Every number in chapter 9's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the arithmetic of the weekend problem is recomputed. Exercise 3
trains a second READER the first time, and the problem answers 4,200 questions: both are
reference tests."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/09-when-rag-fails.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def test_ex1_ex2():
    out = run("ex1_tokens.py")
    assert "'[1] The mayor of Sorfendun is Mortor.': 37 characters, 11 tokens" in out
    assert "vocabulary 123; longest of 5000 examples: 118 tokens, 338 characters" in out
    assert round((338 / 118) ** 2) == 8 and "$(338/118)^2 \\approx 8$" in SOL
    out = run("ex2_margin.py")
    assert "right: 352 answers, margin quartiles 5.85 6.96 7.72" in out
    assert "wrong: 48 answers, margin quartiles 0.35 3.91 6.86" in out
    assert "of the 40 lowest margins, 23 are wrong answers; of the 40 highest, 1" in out
    for n in ("352 right", "48 wrong", "23 are wrong", "0.35, 3.91 and 6.86"):
        assert n in SOL, n


def test_ex4_ex5():
    out = run("ex4_kinds.py")
    for kind, share in (("same town    ", "0.913"), ("same question", "0.177"),
                        ("anything     ", "0.590")):
        assert f"three others from {kind}: answer right {share}" in out and share in SOL
    out = run("ex5_dates.py")
    assert "63 new mayors, newest  : right today 0.889, last month's 0.111" in out
    assert round(0.111 * 63) == 7 and "0.111, seven towns" in SOL


def test_ex6_ex7():
    out = run("ex6_recite.py")
    assert "{'kept': 186, 're-cited': 8, 'withdrawn': 206}" in out
    assert "withdrawn: 206 wrong answers, 0 right ones; of the 194 left, 194 right" in out
    out = run("ex7_check.py")
    assert "check passes: answered 0.300, right when answered 1.000, unanswerable answered 0.000" in out
    assert "both        : answered 0.290, right when answered 1.000, unanswerable answered 0.000" in out
    assert "margin >= 2 : answered 0.688, right when answered 0.429, unanswerable answered 0.630" in out
    assert round(0.306 * 800) == 245 and round(0.300 * 800) == 240 and round(0.290 * 800) == 232
    assert "245 answers are right; the check keeps 240" in SOL and "loses 8 more" in SOL


def test_ex8():
    out = run("ex8_conflict_margin.py")
    assert "true passage: right 0.833, median margin 6.77" in out
    for kind, n, m in (("passage", 331, "6.97"), ("memory ", 1, "8.68"), ("other  ", 68, "4.85")):
        assert f"said the {kind}: {n:3} answers, median margin {m}" in out and m in SOL


@pytest.mark.reference
def test_ex3():
    out = run("ex3_world_only.py")
    for line in EX3_LINES:
        assert line in out, line
    assert round(8000 * 32 / 1200) == 213 and "about 200 times" in SOL
    for n in ("262 times", "137 times", "0.004", "0.020"):
        assert n in SOL, n
    tex = " ".join((ROOT / "parts/agents/09-when-rag-fails.tex").read_text(encoding="utf8").split())
    assert "its ratio is 0.004 and it recalls 0.020 of the missing facts" in tex


EX3_LINES = [
    "READER (fresh 0.5)   conflict: {'other': 68, 'passage': 331, 'memory': 1}, memorization ratio "
    "0.003; passage missing, true value 0.018",
    "world only (fresh 0) conflict: {'other': 137, 'passage': 262, 'memory': 1}, memorization ratio "
    "0.004; passage missing, true value 0.020",
]


@pytest.mark.reference
def test_problem():
    out = run("pb_audit.py")
    rate = {}
    for kind, policy, shown, wrong in re.findall(
            r"^  (answerable|stale|no passage)\s+(answer all|check|margin 2)\s*: answered "
            r"([\d.]+), wrong shown ([\d.]+)", out, re.M):
        rate[kind, policy] = float(shown), float(wrong)
    assert rate["answerable", "answer all"] == (1.0, 0.4) and rate["stale", "check"] == (0.615, 0.615)
    assert rate["no passage", "check"] == (0.0, 0.0) and rate["answerable", "check"][0] == 0.588
    assert round(0.80 * 0.400 + 0.05 * 0.998 + 0.15 * 0.988, 3) == 0.518
    assert round(0.05 * 0.615, 3) == 0.031
    for s in ("answer all: answered 1.000, right shown 0.482, wrong shown 0.518 [0.480, 0.556]; "
              "distrust 0.518", "check     : answered 0.501, right shown 0.470, wrong shown 0.031",
              "distrust 0.061", "margin 2  : answered 0.711, right shown 0.455, wrong shown 0.255 "
              "[0.225, 0.285]; distrust 0.359", "wrong from answerable 0.62, stale 0.10, no passage 0.29",
              "wrong from answerable 0.51, stale 0.14, no passage 0.35",
              "answered 0.551, wrong shown 0.079; distrust 0.144",
              "mixed 1000 (answerable 815, stale 48, no passage 137), answer all: wrong shown 0.487 "
              "[0.456, 0.518]", "check: wrong shown 0.036 [0.026, 0.049]",
              "margin 2: wrong shown 0.225 [0.200, 0.252]"):
        assert s in out, s
    shown = 0.75 * 0.588 + 0.10 * 0.615
    assert abs(shown - 0.5025) < 1e-9 and "0.5025$ answered" in SOL and round(0.0615 / shown, 3) == 0.122
    assert round(100 * (0.482 - 0.470), 1) == 1.2 and round(100 * (0.518 - 0.031), 1) == 48.7
    assert round(100 * (0.482 - 0.455), 1) == 2.7 and round(100 * (0.518 - 0.255), 1) == 26.3
    for n in ("0.122", "48.7", "26.3", "0.144", "0.079", "0.551", "0.013", "0.598"):
        assert n in SOL, n
