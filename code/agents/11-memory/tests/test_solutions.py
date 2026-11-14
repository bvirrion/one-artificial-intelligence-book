"""Every number in chapter 11's solutions: each exercise script runs, and its output holds the
numbers the solution quotes; the arithmetic of the weekend problem is recomputed."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/11-memory.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True,
                          text=True, cwd=EXERCISES, check=True).stdout


def check(out, lines, numbers):
    for line in lines:
        assert line in out, line
    for n in numbers:
        assert n in SOL, n


def test_ex1_ex2():
    check(run("ex1_chatter.py"),
          ["chatter  0.0:    0 questions saved; top match a question   0 of 300; k=1 right 0.887",
           "chatter 0.05:  250 questions saved; top match a question 150 of 300; k=1 right 0.470",
           "chatter  0.2: 1046 questions saved; top match a question 263 of 300; k=1 right 0.123"],
          ["one recalled memory answers 0.887", "1\\,046 are saved", "263"])
    check(run("ex2_halflife.py"),
          ["half-life 7    weight 1.0: never changed 0.910, changed 0.734",
           "half-life 30   weight 1.0: never changed 0.893, changed 0.804",
           "half-life 90   weight 1.0: never changed 0.898, changed 0.788",
           "half-life 365  weight 1.0: never changed 0.921, changed 0.705",
           "half-life 30   weight 0.3: never changed 0.920, changed 0.710",
           "half-life 90   weight 0.3: never changed 0.925, changed 0.687"],
          ["0.910 and 0.734", "0.898 and 0.788", "0.921 and 0.705", "0.920 and 0.710",
           "0.925 and 0.687", "from 0.003 to 0.035"])


def test_ex3_ex4():
    check(run("ex3_rule.py"),
          ["I once trained as a {v}.                 saved  44  kept  44",
           "I tried going {v} once.                  saved  34  kept  34",
           "We are staying in {v} until Sunday.      saved  32  kept  32",
           "We are minding a dog called {v}.         saved  40  kept  40", "kept 150 of 368"],
          ["saves 368 passing mentions", "150 in all"])
    check(run("ex4_passing_knob.py"),
          ["passing 0.0: append all 0.934 (0.977, 0.672); supersede all 0.973 (0.977, 0.943)",
           "passing 0.1: append all 0.925", "supersede all 0.954",
           "passing 0.3: append all 0.899", "supersede all 0.918",
           "passing 0.5: append all 0.871", "supersede all 0.863",
           "passing 0.8: append all 0.847", "supersede all 0.823"],
          ["0.934 against 0.973", "0.925 against 0.954", "0.899 against 0.918",
           "0.871 against 0.863", "0.847 against 0.823", "0.943 against 0.672"])


def test_ex5_ex6_ex7():
    check(run("ex5_live_only.py"),
          ["147 contact rows, 45 superseded, 102 user and kind pairs",
           "after deleting the live rows: 45 rows left in the table, for 25 users, 0 of them live"],
          ["for 102 pairs", "leaves 45 rows in the table, for 25 users"])
    check(run("ex6_profile.py"),
          ["profile: 82.6 tokens a user, right 0.910; recall of 3: right 0.910"],
          ["82.6 tokens", "answers 0.910"])
    check(run("ex7_backup.py"),
          ["after the deletion: []", "after the restore: ['table']",
           "after replaying the log: []"], ["in the table again"])


def test_ex8():
    check(run("ex8_cap.py"),
          ["cap 5   : rows   250; never changed 0.358, changed 0.457",
           "cap 10  : rows   500; never changed 0.600, changed 0.649",
           "cap 20  : rows  1000; never changed 0.831, changed 0.685",
           "cap 40  : rows  2000; never changed 0.924, changed 0.657",
           "cap None: rows  2915; never changed 0.928, changed 0.648"],
          ["0.358 on facts never changed and 0.457", "0.600 and 0.649", "0.831 and 0.685",
           "0.924 and 0.657", "0.928 and 0.648"])


def test_problem():
    out = run("pb_year.py")
    check(out, ["104.0 sessions a user; saved 58.3 memories a user, 15.1 tokens each; kept 32.8"
                " facts and 3.0 passing mentions a user",
                "city     facts  6.12, passing  0.64", "diet     facts  5.56, passing  0.68",
                "job      facts  5.38, passing  0.88", "pet      facts  4.80, passing  0.80",
                "[859, 1545, 2190, 2915] ; 7.99 a day",
                "model 0.917 over 3729 requests, measured 0.925 over 3729",
                "605 of 613, 0.987; measured right 0.881",
                "{'overwritten': 38, 'never saved': 35}"],
          ["the script counts 104.0", "the model gives 0.917", "605 of 613, 0.987",
           "35 come from a new value never saved, and 38"])
    assert round(58.3 * 15.1) in range(878, 882) and "4\\,400" in SOL
    assert round(3.0 / 35.8, 3) == 0.084 and round((58.3 - 35.8) / 58.3, 3) == 0.386
    assert [round(7.99 * d) for d in (91, 182, 274)] == [727, 1454, 2189]
    assert round(1 - 1789 / 2915, 3) == 0.386
    for p, f, n, want in ((0.64, 6.12, 8, 0.917), (0.68, 5.56, 4, 0.918), (0.88, 5.38, 6, 0.883),
                          (0.80, 4.80, 6, 0.881)):
        assert round(1 - p / (p + f) * (1 - 1 / n), 3) == want and f"{want}" in SOL
    assert 120 // 15 == 8 and 120 - 83 == 37 and round(4400 / 120) == 37
