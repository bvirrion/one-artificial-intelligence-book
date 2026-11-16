"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "23-editing-and-inpainting"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("takes the colour 95 times in 100", "s03_strength", "     0.5       0.953    0.391"),
    ("moves its object in half of the edits that pass", "s10_cannot",
     "SDEdit at 0.5: 25 of 64 pass the edited caption, 12 of them moved over 2 px"),
    ("comes back to within 1\\,\\% of its pixels, and at guidance 10 loses 18\\,\\%",
     "s05_invert_cfg", "guidance 10.0: mean error 0.0527, pixels off by over 0.1 17.7%"),
    ("from all of them at step 10 to a third at step 100", "s01_partial",
     "noised to step 100: pixels changed  10.9%, pass rate 0.344"),
    ("from all of them at step 10", "s01_partial", "noised to step  10: pixels changed   2.6%,"
     " pass rate 1.000"),
    ("At strength 0.3 almost no edit changes the colour; at 0.5, 95\\,\\% do", "s02_sdedit",
     "step 30: new colour 0.047"),
    ("39\\,\\% at 0.5", "s02_sdedit", "step 50: new colour 0.953, caption 0.391"),
    ("with a change outside the object of 0.007 to 0.010", "s03_strength",
     "     0.1       0.000    0.000           0.007       0.048"),
    ("the distance to the renderer's exact edit is least, 0.034", "s03_strength",
     "     0.5       0.953    0.391           0.015       0.034"),
    ("the change outside is largest, 0.024", "s03_strength",
     "     1.0       1.000    0.328           0.024       0.041"),
    ("With 100 steps the inverted noise gives the scenes back to within 0.003", "s04_invert",
     "100 steps: rebuilt with mean error 0.0029"),
    ("with 10, 0.029", "s04_invert", " 10 steps: rebuilt with mean error 0.0288"),
    ("its spread is 0.62 to 0.86", "s04_invert", "inverted noise mean +0.020, std 0.617"),
    ("0.7\\,\\% of pixels off by more than 0.1 at scale 1, 9.4\\,\\% at 7.5", "s05_invert_cfg",
     "guidance  7.5: mean error 0.0304, pixels off by over 0.1  9.4%, inverted noise std 1.365"),
    ("The inverted noise has a spread of 1.37 and 1.72", "s05_invert_cfg",
     "inverted noise std 1.719"),
    ("The hole is a fifth of the image", "s06_replace", "hole: 18.7% of the pixels"),
    ("Every fill has an object of the right colour; four in ten pass", "s06_replace",
     "pass rate 0.406 (colour 1.000, shape 0.406); known pixels kept exactly: True"),
    ("nine times the 0.006 of the real scenes", "s07_seam",
     "mean step 0.056, in the real scenes 0.006; steps above 0.1: 12.7%"),
    ("in 16\\,\\% of the border's pairs the object the model drew runs into the edge", "s07_seam",
     "border pairs where a drawn object reaches the edge: 15.6%"),
    ("in 5 fills of 32 it drew no object at all", "s08_resample",
     "r = 10: seam 0.017, object at the edge  4.0%, empty 5, pass rate 0.281, 2000 calls"),
    ("2 and then 5 of the 32 fills come out empty", "s08_resample",
     "r =  5: seam 0.027, object at the edge  7.2%, empty 2, pass rate 0.312, 1000 calls"),
    ("the distance to the exact edit falls from 0.034 to 0.021", "s09_masked_edit",
     "masked, step 50: new colour 0.922, caption 0.453, change outside 0.001, from exact 0.021"),
    ("0.45 and 0.55 against 0.39 and 0.31", "s09_masked_edit",
     "masked, step 70: new colour 0.984, caption 0.547, change outside 0.003"),
    ("nothing outside the mask changes", "s09_masked_edit",
     "largest change outside the mask: 0.0"),
    ("the mask does not help (10 of 29, 0.58)", "s10_cannot",
     "masked at 0.5: 29 of 64 pass the edited caption, 10 of them moved over 2 px;"
     " outline IoU 0.58"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_tradeoff_csv():
    rows = {r["strength"]: r for r in csv.DictReader((FIG / "tradeoff.csv").open())}
    assert rows["0.3"]["colour"] == "0.047" and rows["0.5"]["colour"] == "0.953"
    assert max(float(r["outside"]) for r in rows.values()) < 0.03  # the right axis tops at 0.03
    assert min(rows, key=lambda k: float(rows[k]["exact"])) == "0.5"


def test_inversion_csv():
    rows = {float(r["scale"]): r for r in csv.DictReader((FIG / "inversion.csv").open())}
    assert rows[1.0]["off"] == "0.7" and rows[10.0]["off"] == "17.7"
    assert max(float(r["off"]) for r in rows.values()) < 20  # the axis tops at 20
