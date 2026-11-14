"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/28-project-a-full-paper-reproduction.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/28-project-a-full-paper-reproduction"

CLAIMS = [
    ("the fingerprint \\texttt{9455b0520488c2c3}", "s01_criterion",
     "criteria fingerprint: 9455b0520488c2c3"),
    ("2,823 equations for training, 6,586 held out, chance 0.010", "s02_data",
     "2823 for training, 6586 held out; chance is 1/97 = 0.010"),
    ("For 30\\% of the held-out equations", "s02_data", "in training: 1963 (30%)"),
    ("62,592 parameters", "s03_model", "62,592 parameters"),
    ("fits the training set by step 200 and reaches 0.99 on the held-out equations at step "
     "1550", "s03_model", "training accuracy 0.99 at step 200, held-out accuracy 0.99 at step "
     "1550"),
    ("Training accuracy 0.997 at step 200; held-out accuracy 0.236", "s04_curve",
     "  200  0.997  0.236     0.778              0.006"),
    ("reaches 0.989 by step 800", "s04_curve", "  800  1.000  0.327     0.989"),
    ("from 0.090 to 0.998 in 600 steps", "s04_curve", "1.000              0.998"),
    ("generalisation at 7.8 times the steps of the fit", "s04_curve", "7.8 times"),
    ("at steps 5000 and 3400", "s05_weight_decay", "0.3  [5000, 3400, 'never']"),
    ("by step 2350", "s05_weight_decay", "1.0  [1550, 1150, 2350]"),
    ("ends between 0.30 and 0.34", "s05_weight_decay", "0.30, 0.34, 0.31"),
    ("0.60 at the end", "s05_weight_decay", "0.32, 0.60, 0.31"),
    ("the third has not by then, ending at 0.39", "s05_weight_decay", "0.99, 1.00, 0.39"),
    ("at 0.25, two seeds of three (4350 and 3400)", "s06_fraction",
     "[4350, 3400, 'never']"),
    ("median 1700 at 0.3, 350 at 0.4, 200 at 0.5 and 0.7", "s06_fraction",
     "[1550, 1150, 2350, 1700, 3200]   1700"),
    ("all four claims are reproduced", "s08_verdicts", "C4 enough data   reproduced"),
    ("mean 1990 with a 95\\% interval from 993 to 2987", "s07_seeds",
     "mean 1990, 95% t interval [993, 2987]"),
    ("Seed 0 alone would say 1550, seed 4 alone 3200", "s07_seeds",
     "seed 0 alone: 1550; seed 4 alone: 3200"),
    ("46 numbers in the draft, every one of them with a source", "s09_paper",
     "46 numbers, 46 with a source"),
    ("140 values in the results file", "s09_paper", "140 values"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(1550 / 200, 1) == 7.8
    gaps = [g - 200 for g in (1550, 1150, 2350, 1700, 3200)]
    assert min(gaps) == 950 and sorted(gaps)[2] == 1500
    assert "at least 950 steps after the fit" in TEX and "median of 1,500 steps" in TEX
    assert 1700 / 200 == 8.5 and "8.5 times that at a half" in TEX
    assert round(3200 / 1150, 1) == 2.8 and "by almost a factor of three" in TEX
    assert "about 70\\% of the held-out equations" in TEX


def test_figure_data():
    curve = (FIG / "curve.csv").read_text().splitlines()
    assert curve[0] == "step,train,test,low,high,mirrored,unmirrored"
    assert curve[4].startswith("200,0.9968,0.2361,")
    fraction = (FIG / "fraction.csv").read_text().splitlines()
    never = (FIG / "never.csv").read_text().splitlines()
    assert len(fraction) - 1 == 16 and len(never) - 1 == 4
    assert never[1:] == ["0.2,5000"] * 3 + ["0.25,5000"]
    decay = (FIG / "decay.csv").read_text().splitlines()
    assert decay[0] == "step,w00,w01,w03,w10" and decay[-1].startswith("5000,0.3023,")
