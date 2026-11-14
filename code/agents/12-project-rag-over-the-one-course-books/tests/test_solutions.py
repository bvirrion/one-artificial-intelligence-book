"""Every number in chapter 12's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the arithmetic of the weekend problem is recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/agents/solutions/{HERE.name}.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def check(out, lines, phrases):
    for line in lines:
        assert line in out, line
    for p in phrases:
        assert p in SOL, p


def test_ex1_depth():
    check(run("ex1_depth.py"),
          ["k  1: recall 0.489  cites the source 0.489", "k  3: recall 0.726  cites the source 0.545",
           "k 10: recall 0.840  cites the source 0.520", "k 20: recall 0.905  cites the source 0.517"],
          ["from 0.489 at 1 to 0.726 at 3, 0.785 at 5, 0.840 at 10 and 0.905 at 20",
           "0.489 at 1, 0.545 at 3, then 0.526, 0.520 and 0.517"])


def test_ex2_size():
    check(run("ex2_size.py"),
          ["size  400:  28647 chunks  recall 0.720  cites 0.511  characters handed 1,451",
           "size 1600:   6475 chunks  recall 0.800  cites 0.585  characters handed 6,314",
           "size 3200:   3331 chunks  recall 0.837  cites 0.606  characters handed 12,555"],
          ["28\\,647", "recall 0.720 and citations 0.511, handing on 1\\,451",
           "800 give 0.785 and 0.526 for 2\\,915", "1\\,600 give 0.800 and 0.585 for 6\\,314",
           "3\\,200 give 0.837 and 0.606 for 12\\,555"])
    assert round(12555 / 2915) == 4 and round(0.606 - 0.526, 2) == 0.08


def test_ex3():
    check(run("ex3_phrasing.py"),
          ["What is a X?       recall 0.785  cites the source 0.526",
           "X                  recall 0.775  cites the source 0.532",
           "Define X.          recall 0.748  cites the source 0.486",
           "What does X mean?  recall 0.674  cites the source 0.425"],
          ["the term alone 0.775 and 0.532", "0.748 and 0.486", "0.674 and 0.425"])


def test_ex4():
    check(run("ex4_weights.py"),
          ["weightless []                           quotes the source 169 of 325",
           "weightless ['what']                     quotes the source 190 of 325",
           "weightless ['a', 'an', 'is', 'what']    quotes the source 163 of 325"],
          ["169 answers quote the source", "weighing nothing, 190", "also weighing nothing, 163"])


def test_ex5_ex6():
    check(run("ex5_clusters.py"),
          ["325 questions from 265 chapters", "naive                  0.526 [0.472, 0.581]  width 0.109",
           "clustered by chapter   0.526 [0.470, 0.582]  width 0.112"],
          ["265 chapters", "$[0.472, 0.581]$, of width 0.109", "$[0.470, 0.582]$, of width 0.112"])
    check(run("ex6_two_series.py"),
          ["12 terms, 37 definitions", "a definition cited, no filter: 2; with the series named: 4"],
          ["37 definitions", "2 of the 37", "with the series named, 4"])


def test_ex7_ex8():
    out = run("ex7_draws.py")
    check(out, ["range 0.100  half-width 0.167", "range 0.200  half-width 0.136",
                "range 0.133  half-width 0.146", "range 0.000  half-width 0.187",
                "range 0.067  half-width 0.178", "range 0.167  half-width 0.161"],
          ["0.100 in biology, 0.200 in chemistry, 0.133 in Earth sciences, 0.067 in physics and "
           "0.167 in quantitative finance", "half-widths of 0.136 to 0.187"])
    check(run("ex8_scorer.py"),
          ["sentence BM25 0.477 [0.423, 0.531]",
           "sentence BM25 - idf sum: -0.049 [-0.102, 0.004]  p 0.0691  n 325  discordant 31/47"],
          ["0.477 of the time against 0.526", "$-0.102$ to $0.004$ and $p = 0.069$", "31 questions"])


def test_problem():
    out = run("pb_reading.py")
    check(out, ["biology     38 of  60  rate 0.633  [0.507, 0.744]",
                "chemistry   21 of  60  rate 0.350  [0.242, 0.476]",
                "earth       20 of  60  rate 0.333  [0.227, 0.459]",
                "math        15 of  25  rate 0.600  [0.407, 0.766]",
                "quant       22 of  60  rate 0.367  [0.256, 0.493]",
                "r 0.5: ['chemistry', 'earth', 'quant']", "r 0.4: []",
                "r 0.10: rule of three 30, exact 29, Wilson 35",
                "r 0.05: rule of three 60, exact 59, Wilson 73",
                "r 0.01: rule of three 300, exact 299, Wilson 381",
                "25 error-free questions: rule of three 0.120, exact 0.113, Wilson 0.133",
                "errors at 0.35, upper end below 0.4: 350 questions, 122 errors",
                "one or more 0.141", "each at level 0.9917 (z 2.638)"],
          ["Biology 38 of 60, chemistry 21, Earth sciences 20, mathematics 15 of 25, physics 38, "
           "quantitative finance 22", "$[0.256, 0.493]$", "upper end is 0.493",
           "30 by the rule, 29 exactly, 35 by Wilson", "60, 59 and 73", "300, 299 and 381",
           "0.120 by the rule, 0.113 exactly and 0.133 by Wilson", "350 questions with 122 errors",
           "$1 - 0.975^6 = 0.141$", "$z = 2.638$"])
    assert round(-math.log(0.05), 1) == 3.0
    assert round(1.96 ** 2 * 0.35 * 0.65 / 0.05 ** 2) == 350
    assert round(1 - 0.975 ** 6, 3) == 0.141 and round(1 - 0.05 / 6, 4) == 0.9917
