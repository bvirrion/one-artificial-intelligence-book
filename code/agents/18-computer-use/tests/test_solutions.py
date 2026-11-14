"""Every number in chapter 18's solutions: each exercise script runs, and its output holds the
numbers the solution quotes. ex1 and ex4 need no network and are fast; the others train the
grounder and run the agent hundreds of times (40 s to 75 s) and are reference tests."""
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


def test_ex1_ex4():
    check(run("ex1_keyboard.py"),
          ["banner False dialog False: 93 of 200 sent right, 107 cleared by Cancel",
           "banner True  dialog False: 93 of 200 sent right",
           "banner False dialog True : 0 of 200 sent right"],
          ["sends 93 messages of 200 on calm runs and 93 with a banner, and none with a dialog",
           "on 107 runs it is Cancel"])
    check(run("ex4_tree_dialog.py"),
          ["banner False dialog True : 200 of 200 sent right, 2.80 s, 11.0 reads of the tree",
           "banner True  dialog True : 200 of 200 sent right, 2.80 s, 11.0 reads"],
          ["sends all 200 messages, with or without a banner, in 2.80 seconds and 11 reads"])


@pytest.mark.reference
def test_ex2_ex3():
    check(run("ex2_quarter.py"),
          ["scale 1/4: 150 of 200 sent right", "scale 1/2: 187 of 200 sent right"],
          ["sends 150 messages of 200 on calm runs, against 187 at half scale"])
    check(run("ex3_run_tokens.py"),
          ["one tree as text: 102 tokens; one screenshot at 1/2: 40 tokens",
           "tree read once a run: 102; before and after each move (11 reads): 1122",
           "pixels, wait rule False: 8.0 shots a run, 320 tokens; at 1280 x 800, 10,672",
           "pixels, wait rule True : 16.0 shots a run, 640 tokens; at 1280 x 800, 21,344"],
          ["102 for a run that reads it once, 1\\,122 for one that reads it 11 times",
           "320 tokens for a run of 8 looks without the wait rule, 640 for 16 with it; at 1280 "
           "by 800, 10\\,672 and 21\\,344 tokens"])


@pytest.mark.reference
def test_ex5_ex6():
    check(run("ex5_latency.py"),
          ["after 100 ms, wait rule False: 87 of 100", "after 200 ms, wait rule False: 67 of 100",
           "after 400 ms, wait rule False: 48 of 100", "after 100 ms, wait rule True : 89 of 100",
           "after 200 ms, wait rule True : 79 of 100", "after 400 ms, wait rule True : 67 of 100"],
          ["sends 87, 67 and 48 of 100 when actions land after 100, 200 and 400 ms; with it, "
           "89, 79 and 67"])
    check(run("ex6_window.py"),
          ["every  25 ms: 82 of 100 sent right, 2.32 s, 20.8 shots a run",
           "every  50 ms: 83 of 100 sent right, 2.56 s, 19.2 shots a run",
           "every 100 ms: 79 of 100 sent right, 3.06 s, 18.6 shots a run",
           "every 200 ms: 80 of 100 sent right, 3.91 s, 17.5 shots a run",
           "every 400 ms: 83 of 100 sent right, 5.87 s, 17.7 shots a run"],
          ["sends 82, 83, 79, 80 and 83 of 100 banner runs, in 2.32, 2.56, 3.06, 3.91 and 5.87 "
           "seconds, with 20.8 to 17.5 screenshots"])


@pytest.mark.reference
def test_ex7_ex8():
    check(run("ex7_verify.py"),
          ["without the check: 187 of 200; with it: 187 of 200 sent right",
           "hit the wrong box: 12"],
          ["187 of 200 messages sent without it, 187 with it, and 12 runs send a message with "
           "the wrong text"])
    check(run("ex8_one_size.py"),
          ["trained on all sizes  0.57  0.84  0.94  0.89  0.94  0.98  0.99  0.93  0.86",
           "trained on size 1.0   0.19  0.29  0.59  0.67  0.92  0.99  0.99  0.91  0.81"],
          ["0.19 at 9 pixels, 0.29 at 11, 0.59 at 13, and 0.92 to 0.99 from 16 to 20",
           "0.57 to 0.99 of the time across the nine row heights"])


@pytest.mark.reference
def test_problem():
    check(run("pb_quarter.py"),
          ["1/2: cell 8 px; median |dy| 2.2 px, |dx| 33.6 px; |dy| over 9 px 0.092; on target "
           "0.978", "1/4: cell 16 px; median |dy| 3.2 px, |dx| 24.2 px; |dy| over 9 px 0.126; "
           "on target 0.836", "1/8: cell 32 px; median |dy| 4.9 px, |dx| 27.3 px; |dy| over 9 "
           "px 0.161; on target 0.300", "smallest 13 px; four clicks at row 18: 0.94",
           "smallest none; four clicks at row 18: 0.52", "four clicks at row 18: 0.01",
           "1/2: 40, 640, 680", "1/4: 12, 192, 368", "1/8: 4, 64, 5736",
           "0 of 936; every one in the top left 100 x 64 of the screen"],
          ["(2) Down, a median of 2.2, 3.2 and 4.9 pixels; across, 33.6, 24.2 and 27.3",
           "(3) 0.092, 0.126 and 0.161", "(4) 0.978, 0.836 and 0.300", "(9) 0.94, 0.52 and 0.01",
           "(13) 680, 368 and 5\\,736 tokens", "(16) None: 0 of 936"])
