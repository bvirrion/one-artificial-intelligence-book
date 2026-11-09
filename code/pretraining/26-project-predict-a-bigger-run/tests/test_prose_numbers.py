"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/26-project-predict-a-bigger-run.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("the longest of them 76 seconds of G4", "s02_small", "G4     1,048,576    1    3.3555     76.4"),
    ("the run reached 2.722, below the whole interval", "s05_run", "held-out loss 2.7218"),
    ("{16 s later: the run's manifest}", "s06_score", "written 0.3 minutes before the run began"),
    ("error $+0.05$, inside, interval score 0.20", "s01_goal",
     "written first: actual 2.75, error +0.05, inside True, interval score 0.20, line +0.20"),
    ("Scored against a run that began 59 seconds before it was written, it is refused", "s01_goal",
     "refused (the prediction was written 59 s after the run began)"),
    ("the toy prediction, written 59 seconds after its run began, is refused", "s01_goal", "written 59 s after"),
    ("widened after it was hashed, it is refused", "s01_goal", "widened after it was hashed: refused"),
    ("written with a 64-digit hash", "s01_goal", "64 hex digits"),
    ("from 3.9 to 76.4 seconds each on this laptop: 6.7 minutes in all, $1.33 \\times 10^{13}$ operations", "s02_small",
     "13 small runs, 6.7 minutes cold, 1.33e+13 FLOPs in all"),
    ("The target has 934\\,656 parameters, 2.11 times the largest, four times the tokens and 8.7 times the compute",
     "s02_small", "934,656 parameters (2.11 x the largest), 4 x the tokens, 2.34e+13 FLOPs (8.7 x the largest small"),
    ("The small runs see at most 0.28 passes of the training split; the target 1.13", "s02_small",
     "small runs at most 0.28, target 1.13"),
    ("It is 8.7 times larger than the largest of them", "s02_small", "(8.7 x the largest small run)"),
    ("The floor form and Kaplan's fit the thirteen runs equally, rmse 0.037", "s03_fit", "hoffmann    0.037  0.088"),
    ("left out, Kaplan's errs 0.060, the floor form 0.088 and the line 0.101", "s03_fit", "kaplan      0.037  0.060"),
    ("left out, Kaplan's errs 0.060, the floor form 0.088 and the line 0.101", "s03_fit", "line        0.055  0.101"),
    ("Their predictions at the target are 3.238, 2.920 and 2.897", "s03_fit", "3.238    3.043 to 3.296"),
    ("Their predictions at the target are 3.238, 2.920 and 2.897", "s03_fit", "2.897    2.744 to 3.082"),
    ("The rule chooses Kaplan's: 2.920, from 2.856 to 3.176", "s03_fit",
     "chosen by leave-one-out error: kaplan, 2.920 (2.856 to 3.176)"),
    ("its data exponent $b$ ends at its upper bound of 2", "s03_fit", "E 2.92, a 0.238, b 2,"),
    ("0.084 in parameters and 0.13 in tokens", "s03_fit", "aP 0.084, aD 0.13,"),
    ("On the record: held-out loss 2.920, 90\\,\\% interval 2.856 to 3.176, from 13 runs", "s04_predict",
     "on the record: held_out 2.920, 90% interval 2.856 to 3.176, 13 runs; sha256 beside it"),
    ("persistence at 3.346, and \\cref{ch:pre:fitting-a-scaling-law}'s two predictions, 2.845 and 2.712", "s04_predict",
     "rivals: ch20 floor 2.845, ch20 kaplan 2.712, hoffmann 3.238, line 2.897, persistence 3.346"),
    ("The plan: 664 seconds for the loop, 471 MiB at the peak", "s04_predict",
     "plan: 664 s for the loop, 471 MiB at peak"),
    ("4\\,096 updates and 40 evaluations, never resumed, fingerprint \\texttt{be04645e5774}", "s05_run",
     "4,096 updates, 40 evaluations, resumed at [], fingerprint be04645e5774"),
    ("Held-out loss 2.7218; on this laptop the loop took 378 seconds and the peak memory was 526 MiB", "s05_run",
     "held-out loss 2.7218; the loop took 378 s; peak memory 526 MiB"),
    ("Written 0.3 minutes before the run began", "s06_score", "written 0.3 minutes before the run began"),
    ("Predicted 2.920 (2.856 to 3.176), actual 2.7218: error $+0.199$, outside the interval, interval score 3.009",
     "s06_score", "actual 2.7218; error +0.199; inside the interval: False; interval score 3.009"),
    ("Kaplan law $-0.010$, its floor form $+0.123$, the line $+0.175$, the floor form here $+0.516$, persistence "
     "$+0.624$", "s06_score", "rival ch20 kaplan  2.712  error -0.010"),
    ("its floor form $+0.123$", "s06_score", "rival ch20 floor   2.845  error +0.123"),
    ("the line $+0.175$", "s06_score", "rival line         2.897  error +0.175"),
    ("the floor form here $+0.516$", "s06_score", "rival hoffmann     3.238  error +0.516"),
    ("persistence $+0.624$", "s06_score", "rival persistence  3.346  error +0.624"),
    ("Time on this laptop 0.57 of the plan; memory 1.12", "s06_score", "ratio 0.57"),
    ("Time on this laptop 0.57 of the plan; memory 1.12", "s06_score", "ratio 1.12"),
    ("The loop took 378 seconds against 664", "s06_score", "time: planned 664 s, took 378 s"),
    ("The peak memory was 526 MiB against the probe's 471", "s06_score", "memory: planned 471 MiB, peak 526 MiB"),
    ("At G3 on 2\\,048\\,000 tokens the Kaplan law predicts 3.286 against 3.1030, the floor form 3.406 and the line 3.252",
     "s07_second", "kaplan   G3 on 2,048,000 (ch. 17) predicted 3.286 (3.215 to 3.419); actual 3.1030; error +0.183"),
    ("the floor form 3.406", "s07_second", "hoffmann G3 on 2,048,000 (ch. 17) predicted 3.406 (3.299 to 3.445)"),
    ("the line 3.252", "s07_second", "line     G3 on 2,048,000 (ch. 17) predicted 3.252 (3.182 to 3.393)"),
    ("At Book~5's base model Kaplan's predicts 2.763 against 2.5175, outside; the line 2.642, inside", "s07_second",
     "kaplan   BASE (Book 5)            predicted 2.763 (2.610 to 3.155); actual 2.5175; error +0.246; inside False"),
    ("the line 2.642, inside", "s07_second", "predicted 2.642 (2.430 to 2.970); actual 2.5175; error +0.125; inside True"),
    ("by 0.18, outside an interval 0.20 wide", "s07_second", "error +0.183; inside False"),
    ("G5 on 1\\,048\\,576 tokens changes nothing: 2.920", "s08_diagnose",
     "add G5 on 1,048,576     predicts 2.920, error +0.198"),
    ("G4 on 4\\,194\\,304 halves the error, to $+0.100$, and raises the size exponent from 0.084 to 0.140",
     "s08_diagnose", "add G4 on 4,194,304     predicts 2.822, error +0.100;  aP 0.140"),
    ("Both together give $+0.097$; the big run itself $+0.087$, with an rmse of 0.049", "s08_diagnose",
     "add both                predicts 2.819, error +0.097"),
    ("the big run itself $+0.087$, with an rmse of 0.049", "s08_diagnose",
     "add the big run itself  predicts 2.809, error +0.087;  aP 0.117, aD 0.140, rmse 0.049"),
    ("Even with the big run in the fit, the law predicts it 0.087 too high", "s08_diagnose", "error +0.087"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(2.34 / 1.33, 2) == 1.76 and round(3.009 / 0.320) == 9  # nine times the width; 1.76 times all 13
    assert round(2.920 - 2.856, 3) == 0.064 and round(3.176 - 2.920, 3) == 0.256  # the lopsided interval
    assert round(2.920 - 2.7218, 3) == 0.198 and round(2.856 - 2.7218, 3) == 0.134 and round(3.176 - 2.856, 3) == 0.320
    assert round(0.320 + 20 * (2.856 - 2.7218), 2) == 3.00 and round(20 * 0.1344, 2) == 2.69  # width and penalty
    assert round(2.780 - 2.615, 3) == 0.165  # ch. 20's Kaplan interval holds the run and scores its width
    assert round(664 / 378, 2) == 1.76 and round(526 / 471 - 1, 2) == 0.12
    assert round(0.199 / 0.027) == 7  # repetition's cost at about one pass: a seventh of the miss
    assert round(11_264_000 / 4_194_304, 2) == 2.69  # Book 5's base run: almost three times the target's tokens
    assert round(3.419 - 3.215, 3) == 0.204 and 2.8023 < 2.92  # ch. 17's interval; G4 on 4M below the floor


def test_the_chapter_names_no_individual_and_has_no_placeholder():
    assert not re.search(r"QQ[A-Z0-9]", TEX)
    assert "@" not in TEX
