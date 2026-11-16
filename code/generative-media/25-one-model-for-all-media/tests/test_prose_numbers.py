"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. Timed steps (steps/MEASURED.txt) are checked only for their untimed digits."""

import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "25-one-model-for-all-media"
TEX = " ".join(
    re.sub(
        r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}",
        r"\1",
        (ROOT / f"parts/generative-media/{NAME}.tex").read_text(encoding="utf8"),
    ).split()
)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/generative-media/{NAME}"
CH = ROOT / "code/generative-media"

CLAIMS = [
    ("word error rate is 14.2\\,\\%", "s01_cascade", "word error rate 14.2%"),
    ("count 77.7\\,\\%, question 73.3, first word 22.3, mean 57.8", "s01_cascade",
     "true text     count  77.7  question  73.3  first word  22.3  mean  57.8"),
    ("76.0, 74.3, 19.3, mean 56.6", "s01_cascade",
     "recognised    count  76.0  question  74.3  first word  19.3  mean  56.6"),
    ("product 66.3, measured 76.0", "s02_compound",
     "count       recogniser  85.3%  x  text model  77.7%  =   66.3%   measured  76.0%"),
    ("product 20.2, measured 19.3", "s02_compound",
     "first word  recogniser  90.3%  x  text model  22.3%  =   20.2%   measured  19.3%"),
    ("shape 33.0, size 97.6, where 36.9, mean 65.5", "s03_specialists",
     "shape  33.0  size  97.6  where  36.9  mean  65.5"),
    ("count 71.7\\,\\%, question 73.3, first word 1.3, mean 48.8", "s03_specialists",
     "count  71.7  question  73.3  first word   1.3  mean  48.8"),
    ("shape 42.2, size 98.5, where 50.0, mean 71.0", "s04_shared",
     "shape  42.2  size  98.5  where  50.0  mean  71.0"),
    ("count 73.3\\,\\%, question 72.7, first word 1.7, mean 49.2", "s04_shared",
     "count  73.3  question  72.7  first word   1.7  mean  49.2"),
    ("shape 43.7, size 98.5, where 60.7, mean 74.3", "s05_capacity",
     "shape  43.7  size  98.5  where  60.7  mean  74.3"),
    ("count 73.3\\,\\%, question 73.3, first word 3.3, mean 50.0", "s05_capacity",
     "count  73.3  question  73.3  first word   3.3  mean  50.0"),
    ("medians of 50", "s06_cost", "(median of 50)"),
    ("the cascade answers \\emph{u}", "s07_debug",
     "said 'upus hasami latos'; transcript 'upus hasami latos'; cascade 'u'"),
    ("The shared model answers \\emph{po}", "s07_debug", "shared model 'po'; its input:"),
    ("3, 23, 12, 30", "s07_debug", "   3 23 12 30 1 22"),
    ("speech 56.6, images 65.5", "s08_decision", "cascade + image model     56.6    65.5"),
    ("Two specialists: 48.8 and 65.5", "s08_decision", "two specialists           48.8    65.5"),
    ("One shared model: 49.2 and 71.0", "s08_decision", "one shared model          49.2    71.0"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_other_chapters():
    ch23 = " ".join(p.read_text(encoding="utf8")
                    for p in (CH / "23-audio-inside-language-models/outputs").glob("s*.txt"))
    for n in ("161.2 a second", "32.5 positions", "first word  14.7%", "7.0 a second"):
        assert n in ch23, n
    ch22 = (CH / "22-vision-inside-language-models/outputs/s05_answers.txt").read_text(
        encoding="utf8")
    assert "mean  69.4" in ch22
    for phrase in ("stage~2's 69.4", "14.7 for chapter~23's units model", "161.2 codec tokens",
                   "32.5 positions a sentence", "within a point of 74.0"):
        assert phrase in TEX, phrase


def test_by_hand():
    assert round(71.0 - 65.5, 1) == 5.5 and round(96.1 - 86.9, 1) == 9.2
    assert round(42.2 - 33.0, 1) == 9.2 and round(50.0 - 36.9, 1) == 13.1
    assert round(74.3 - 71.0, 1) == 3.3 and round(50.0 - 49.2, 1) == 0.8
    assert round(36.9 / 13.5, 1) == 2.7 and round(1612 / 70, 1) == 23.0
    for phrase in ("on images, 5.5 points", "colour up 9.2, shape 9.2 and \\emph{where} 13.1",
                   "buys 3.3 points on images", "and 0.8 on speech", "2.7 times faster",
                   "23 times the text"):
        assert phrase in TEX, phrase


def test_chart():
    rows = {r["system"]: r for r in csv.DictReader(open(FIG / "media.csv", encoding="utf8"))}
    assert rows["specialist"]["images"] == "65.5" and rows["specialist"]["speech"] == "48.8"
    assert rows["shared r8"]["images"] == "71.0" and rows["shared r32"]["speech"] == "50.0"
    assert "Images 65.5, 71.0 and 74.3; speech 48.8, 49.2 and 50.0" in TEX
