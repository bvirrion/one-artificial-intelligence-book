"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "21-text-conditioning-and-guidance"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("with another scene's caption they pass 0.6\\,\\% of the time", "s01_scenes",
     "other captions: count 0.492, colour 0.150, shape 0.030, size 0.020, place 0.022, all 0.006"),
    ("passes all 500 real scenes", "s01_scenes", "own captions  : count 1.000, colour 1.000"),
    ("The text encoder has 102\\,272 parameters and the U-Net 235\\,427", "s02_text_model",
     "text encoder 102,272 parameters, U-Net 235,427"),
    ("the padding gets none", "s03_cross_attention", "largest weight on padding: 0.000"),
    ("the right number of objects 75\\,\\% of the time, the named colours 71\\,\\%",
     "s04_train", "samples    : count 0.750, colour 0.710, shape 0.120, size 0.115, place 0.510,"
     " all 0.105"),
    ("raises it to 68.5\\,\\% at scale 1, 79.5\\,\\% at 3 and 88.5\\,\\% at 10", "s05_classifier_guidance",
     "scale  1.0: 0.685"),
    ("raises it to 68.5\\,\\% at scale 1, 79.5\\,\\% at 3 and 88.5\\,\\% at 10", "s05_classifier_guidance",
     "scale 10.0: 0.885"),
    ("19\\,\\% of the unconditional samples have a red object", "s05_classifier_guidance",
     "scale  0.0: 0.190"),
    ("Colour rises from 0.710 to 0.800 at $w = 2$ and place from 0.510 to 0.630 at $w = 3$",
     "s06_cfg", "  2.0  0.110  0.800  0.140  0.135  0.610         5.10      0.005"),
    ("to 0.750 and 0.585 at $w = 10$", "s06_cfg",
     " 10.0  0.165  0.750  0.195  0.190  0.585         2.42      0.072"),
    ("5.78 pixels between samples at $w = 1$, 3.50 at $w = 3$", "s06_cfg",
     "  3.0  0.130  0.780  0.150  0.145  0.630         3.50      0.007"),
    ("a pass rate of 0.165 against 0.150 and more spread, 3.50 pixels against 2.90", "s07_threshold",
     "  5.0        yes  0.165  0.610         3.50      0.002"),
    ("the pass rate falls to 0.040", "s07_threshold", " 10.0        yes  0.040  0.480         2.25"),
    ("0.045 against 0.130, with the named colours present in 22.5\\,\\% of samples against 78.0\\,\\%",
     "s08_no_dropout", "text-no-dropout   3.0  0.045  0.225  0.175         4.74"),
    ("a pass rate of 0.110 against 0.105", "s08_no_dropout", "text-no-dropout   1.0  0.110  0.620"),
    ("\\texttt{check\\_caption} passes 2.0\\,\\% of the 252 captions", "s09_checker",
     "check_caption: passes 1.000 of true captions, 0.020 of 252 with the positions reversed"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return {float(r["scale"]): r for r in csv.DictReader((FIG / name).open())}


def test_guidance_csv_matches_the_steps_and_the_text():
    plain, thresholded = rows("guidance.csv"), rows("guidance_thresholded.csv")
    assert plain[10.0]["count"] == "0.730" and thresholded[10.0]["count"] == "0.270"
    assert "the count claim falls from 0.730 to 0.270" in TEX
    assert thresholded[5.0]["all"] == "0.165" and thresholded[10.0]["all"] == "0.040"
    assert max(float(x["spread"]) for x in [*plain.values(), *thresholded.values()]) < 8
