"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/24-reproducing-a-paper.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/24-reproducing-a-paper"

CLAIMS = [
    ("Six of eight details are stated", "s02_setup", "stated: 6 of 8"),
    ("The family spans 7,488 to 103,680 parameters", "s03_models", "(103,680 parameters)"),
    ("At width 48 exact match is 0.755 for seed 1", "s03_models",
     "width 48 ( 59,328 parameters)  exact 0.755 0.107 0.095"),
    ("jump share 0.49", "s04_metrics", "0.457        0.49       3.97"),
    ("jump share 0.81 each", "s04_metrics", "0.789        0.81       9.67"),
    ("goes from 0.449 to 0.759", "s04_metrics", "0.429     0.449     0.759"),
    ("3.97 for exact match", "s04_metrics", "3.97"),
    ("halves its jump share, from 0.81 to 0.40", "s05_missing",
     "edit in 3-digit tokens    0.49 [0.44, 0.54]  0.40 [0.36, 0.45]   no    no    not"),
    ("seed 3 alone reproduces it", "s05_missing",
     "seed 3 only               0.81 [0.75, 0.86]  0.35 [0.32, 0.39]   yes   yes   reproduced"),
    ("A bar of 0.4, or seed 1 or 2 alone, makes it partly reproduced", "s05_missing",
     "threshold 0.4             0.49 [0.44, 0.54]  0.81 [0.77, 0.83]   yes   no    partly"),
    ("exceeds a line's by 0.56, interval 0.52 to 0.59", "s06_tost",
     "less a line's +0.56, 90% interval [+0.52, +0.59], margin +-0.15"),
    ("with $p = 0.000$; the second cannot reject", "s06_tost", "p = 0.000; test 2"),
    ("$p = 1.000$", "s06_tost", "p = 1.000"),
    ("0.44 to 0.54 straddles 0.5", "s06_tost", "90% interval [0.44, 0.54], bar 0.5"),
    ("consistent with anything up to 0.92\\%", "s06_tost", "right 0 [0.00%, 0.92%]"),
    ("but 23, 10 and 54 of 10,000", "s06_tost",
     "right 23 [0.15%, 0.34%], 10 [0.05%, 0.18%], 54 [0.41%, 0.70%]"),
    ("p is 0.84 on 100 sums", "s07_difference_fallacy", "exact  100 sums  change -0.019  p = 0.84"),
    ("from $-0.155$ to $+0.134$", "s07_difference_fallacy", "90% [-0.155, +0.134]"),
    ("$-0.014$ to $+0.047$", "s07_difference_fallacy",
     "edit   400 sums  change +0.019  p = 0.36  90% [-0.014, +0.047]  within +-0.05: True"),
    ("$-0.089$ to $+0.030$", "s07_difference_fallacy", "p = 0.37  90% [-0.089, +0.030]"),
    ("1,687,886 times smaller", "s08_scope", "their largest is 1,687,886 times ours"),
    ("span a factor of 13.8, the paper's 500", "s08_scope", "factor 13.8, theirs 500"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(23 / 10000 * 100, 2) == 0.23 and round(54 / 10000 * 100, 2) == 0.54
    assert "0.23\\%, 0.10\\% and 0.54\\%" in TEX
    assert "from 0.44--0.54 to 0.40--0.87" in TEX and "margin of 0.60" in TEX


def test_figure_data():
    curves = (FIG / "curves.csv").read_text().splitlines()
    assert curves[0].startswith("width,exactmean,exact1") and len(curves) == 6
    assert curves[4].startswith("48,0.3192,0.7550,0.1075,0.0950")
    choices = (FIG / "choices.csv").read_text().splitlines()
    assert choices[1] == "0,seed 3,0.807,0.751,0.856,0.353,0.317,0.393"
    assert choices[-1].startswith("5,registered,0.487,0.439,0.542,0.807")
    tost = (FIG / "tost.csv").read_text().splitlines()
    assert tost[4] == "3,edit 400,0.0191,-0.0135,0.0467"
