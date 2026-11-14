"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/18-seeds-and-variance.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/18-seeds-and-variance"

CLAIMS = [
    ("span 1.33 points, with a standard deviation of 0.42", "s01_ten",
     "mean 97.50  sd 0.42  range 97.00 to 98.33: 1.33 points"),
    ("from 96.33 to 98.33, with a standard deviation of 0.44", "s02_hundred",
     "mean 97.45  sd 0.44  5% 96.67  95% 98.00  min 96.33  max 98.33"),
    ("give means from 97.13 to 97.73", "s06_cherry", "means of the 20 groups of 5: 97.13 to 97.73"),
    ("with a standard deviation of 0.28 points", "s03_split",
     "init fixed, order varied: sd 0.28; order fixed, init varied: sd 0.39"),
    ("Half the variance belongs to the init, almost none to the order alone", "s03_split",
     "order         variance 0.003  sd 0.06 points    2%"),
    ("give accuracies from 97.33 to 98.67", "s03_split", "init 1, orders 0-9: 97.33 to 98.67"),
    ("only 11 images ever change", "s04_eval_noise",
     "images on which the 100 pairs ever disagree: 11 of 300"),
    ("image sampling contributes 0.91 points against 0.44", "s04_eval_noise",
     "one run                   0.44    0.91"),
    ("0.78 points, barely fall below", "s04_eval_noise", "mean of 100 runs          0.04    0.78"),
    ("puts it ahead 49 times in 100, behind 18 and level 33", "s05_how_many",
     "warm-up ahead 49, behind 18, tied 33 of 100"),
    ("it is behind 28\\% of the time", "s05_how_many", "ahead 53%, behind 28%"),
    ("78\\% of the time by single runs and 94\\% by five runs each", "s05_how_many",
     "    5  0.94  1.00  1.00"),
    ("The best of five sits 0.55 points above the mean, 1.23 standard deviations", "s06_cherry",
     "best of 5, 20 groups: +0.55 points over the mean, 1.23 sd"),
    ("wins 1\\,852 times in 2\\,000", "s06_cherry", "ahead in 1852 of 2000, by +0.49 points"),
    ("ranges from 0.433 to 0.527 over ten seeds, with a standard deviation of 0.025", "s07_lm",
     "new_words    0.479 0.025 0.433 0.527     0.029"),
    ("by 1.7 and 1.1 standard deviations", "s08_relative", "     300   0.32    0.38       +0.06     1.7"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(1852 / 2000, 2) == 0.93 and "93\\% of the time" in TEX
    assert round(97.73 - 97.13, 2) == 0.6 and round(0.23 / 0.44, 1) == 0.5
    assert 2 * 100 + 2 * 90 == 380 and "380 runs in all" in TEX


def test_figure_data():
    comp = (FIG / "components.csv").read_text().splitlines()
    assert comp[1] == "0,init,0.0747" and comp[4] == "3,images,0.8273"
    hist = (FIG / "hist.csv").read_text().splitlines()
    assert sum(int(r.split(",")[2]) for r in hist[1:]) == 100
    assert sum(int(r.split(",")[3]) for r in hist[1:]) == 100
    rank = (FIG / "ranking.csv").read_text().splitlines()
    assert rank[1].startswith("1,0.78") and rank[5].startswith("5,0.94")


def test_chapter_17_agrees():
    """Seeds 0-9 with init = order = seed are chapter 17's runs of its new recipe."""
    ch17 = (ROOT / "code/evaluation/17-designing-an-experiment/outputs/s03_control.txt").read_text()
    assert "new      mean 0.9750" in ch17
    assert "mean 97.50" in (OUT / "s01_ten.txt").read_text()
