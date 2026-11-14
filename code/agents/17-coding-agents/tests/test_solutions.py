"""Every number in chapter 17's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. All are exact on seeded runs; ex5, ex6, ex7 and the problem run
the loop hundreds of times (30 s to 2 min) and are reference tests."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True, timeout=300).stdout


def check(out, lines, phrases):
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_ex1_ex2_ex3():
    check(run("ex1_map.py"),
          ["the files of shop/: 3078 tokens; the full map: 1255 tokens, 31 lines, 24 definitions",
           "budget 100:   59 tokens,  1 lines,  0 definitions",
           "budget 200:  197 tokens,  6 lines,  3 definitions",
           "budget 400:  359 tokens, 10 lines,  6 definitions",
           "budget 800:  793 tokens, 19 lines, 14 definitions",
           "lines cut to 40 characters: 829 tokens, 24 definitions"],
          ["take 3\\,078 tokens and the full map 1\\,255, 31 lines with 24 definitions",
           "At 100 tokens the map shows 1 line and no definition; at 200, 6 lines and 3 "
           "definitions; at 400, 10 and 6; at 800, 19 and 14", "it takes 829 tokens"])
    check(run("ex2_edit_cost.py"),
          ["20 fixes: edit 31 to 95 tokens, mean 62; whole file 480 to 788, mean 596",
           "the whole file costs 9.6 times the edit"],
          ["the edit takes 31 to 95 tokens, 62 on average, and the whole file 480 to 788, 596 "
           "on average: 9.6 times the edit"])
    check(run("ex3_tarantula.py"),
          ["ochiai   : first 11, first five 18, mean rank 3.30 over 23 bugs",
           "tarantula: first 10, first five 17, mean rank 3.61 over 23 bugs"],
          ["first for 11 bugs and in the first five for 18, with a mean rank of 3.30 over the "
           "23 bugs", "Tarantula, 10, 17 and 3.61"])


def test_ex4_ex8():
    check(run("ex4_more_tests.py"),
          ["visible           : first 11, first five 18, mean rank 3.30",
           "visible and hidden: first 11, first five 20, mean rank 2.61",
           "failing tests a bug: visible 1.29, visible and hidden 2.38",
           "  dates_leap_century: rank 8 -> 2", "  dates_month_index: rank 10 -> 4"],
          ["ranks first 11 times and in the first five 18 times, with a mean rank of 3.30; "
           "with the hidden tests too, 11, 20 and 2.61", "go from 1.29 to 2.38",
           "the leap-year bug from 8 to 2 and \\texttt{dates\\_month\\_index} from 10 to 4"])
    out = run("ex8_mutants.py")
    check(out, ["39 mutants; killed by {'both': 30, 'visible only': 3, 'hidden only': 2, "
                "'neither': 4}", "visible mutation score 0.85"],
          ["Of 39 mutants, 30 are killed by both suites, 3 by the visible tests only, 2 by the "
           "hidden tests only, and 4 by neither", "a mutation score of 0.85"])
    assert out.count("survives the visible tests") == 6 and "Six mutants survive" in SOL


@pytest.mark.reference
def test_ex5_ex6_ex7():
    check(run("ex5_odds.py"),
          ["right=0.2: visible green 52 of 72, hidden green too 51, 3.3 attempts a green run",
           "right=0.5: visible green 57 of 72, hidden green too 56, 2.2 attempts a green run",
           "right=0.9: visible green 58 of 72, hidden green too 57, 2.1 attempts a green run"],
          ["makes 52, 57 and 58 of 72 runs green, of which 51, 56 and 57 are right, in 3.3, "
           "2.2 and 2.1 attempts"])
    check(run("ex6_review.py"),
          ["review off: refused {}; false greens 38",
           "review on : refused {'special': 74}; false greens 2"],
          ["38 runs end green and wrong; with it, 74 special-case patches are refused and 2 "
           "false greens remain"])
    check(run("ex7_flaky.py"),
          ["flaky test out: visible green 57 of 72, right 56, fixes reverted 0",
           "flaky test in : visible green 50 of 72, right 50, fixes reverted 5"],
          ["57 runs of 72 go green and 56 are right, and no fix is reverted; with it, 50 go "
           "green, 50 are right, and 5 right fixes are reverted"])


@pytest.mark.reference
def test_problem():
    out = run("pb_budget.py")
    check(out,
          ["visible green within 1, 3, 10, 20 attempts: 0.558, 0.717, 0.850, 0.942",
           "reachable 0.942; first-attempt success among them 0.593; predicted at 3: 0.878",
           "a green run takes 3.40 attempts on average",
           "at 3, 10, 20: 1.98, 3.80, 4.80", "units a right run: 3.09, 5.37, 6.63",
           "right within 1, 3, 10, 20: 0.550, 0.642, 0.708, 0.725",
           "false greens among greens: 0.015, 0.105, 0.167, 0.230",
           "share  0.0:  0 tests moved; green 70, right 52, false greens 18 (0.257 of greens)",
           "share 0.25:  5 tests moved; green 69, right 53, false greens 16 (0.232 of greens)",
           "share  0.5: 10 tests moved; green 63, right 53, false greens 10 (0.159 of greens)",
           "share 0.75: 16 tests moved; green 62, right 56, false greens 6 (0.097 of greens)"],
          ["(1) 0.558, 0.717, 0.850 and 0.942", "0.593 of the reachable runs",
           "predicts 0.878 at three attempts, against 0.717", "(5) 3.40 attempts",
           "(6) 1.98, 3.80 and 4.80 units", "(7) 3.09, 5.37 and 6.63",
           "(11) 0.550, 0.642, 0.708 and 0.725", "(12) 0.015, 0.105, 0.167 and 0.230",
           "18, 16, 10 and 6 false greens: 0.257, 0.232, 0.159 and 0.097",
           "70, 69, 63 and 62 runs go green"])


def test_problem_arithmetic():
    assert round((4.80 - 3.80) / (0.725 - 0.708)) == 59 and "about 59 units" in SOL
    assert round((3.80 - 1.98) / (0.708 - 0.642)) == 28 and "about 28 from 3 to 10" in SOL
