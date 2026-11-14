"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/21-debugging-research.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/21-debugging-research"

CLAIMS = [
    ("lifts the digits network from 98.33\\% to 100\\%", "s01_too_good",
     "gain +1.67 points: 5 more of the 300 evaluation images"),
    ("a gain of 1.67 points, five images", "s01_too_good",
     "new: evaluation 100.00%, training 100.00%"),
    ("The honest augmentation loses 1.00 point", "s02_bugs",
     "new augmentation, honest               97.33     -1.00"),
    ("the scaling bug loses 1.33", "s02_bugs",
     "scaling fit on all data                97.00     -1.33"),
    ("a gain of 0.33 to 1.67 points", "s02_bugs",
     "best of 20 seeds reported              98.67     +0.33"),
    ("The method gains a point, 99.33\\% against 98.33\\%", "s02_bugs",
     "metric counts a near miss              99.33     +1.00"),
    ("Four checks raise an alarm", "s03_checklist", "reruns    training runs 5: passes"),
    ("the leaks four each, the metric bug two", "s04_matrix",
     "alarms per bug: honest 0, leak 4, feature 4, path 4, top2 2, lucky 1, fit_all 1"),
    ("Two false alarms in 20 runs, both from the reruns", "s05_clean",
     "old recipe       reruns 1, shuffled 0, sanity 0, overlap 0, metric 0, gap 0"),
    ("The best orders cost 0.83 runs on average and the worst 5.67", "s06_order",
     "720 orders: best 0.83 runs, median 1.83, worst 5.67"),
    ("Running the cheapest checks first costs 1.00", "s06_order",
     "as listed 5.67; cheapest first 1.00"),
    ("in three probes after the full set", "s07_bisect",
     "delta debugging finds: augment+leak in 3 more probes"),
    ("smoothing gains 0.17 points, with an interval from $-0.10$ to $+0.43$", "s08_survives",
     "smoothing 98.47, old 98.30: +0.17 [-0.10, +0.43] points over 10 seeds"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert 1100 + 1100 == 2200 and 2 * 300 == 600 and "finds 600 too many" in TEX
    assert "its trusted score, 97.33\\%" in TEX and "0.63 points over 40 seeds" in TEX
    assert "39 of 40 honest seeds" in TEX and round(5 / 6, 2) == 0.83


def test_figure_data():
    matrix = (FIG / "matrix.csv").read_text().splitlines()
    assert len(matrix) == 1 + 7 * 6 and sum(r.endswith(",1") for r in matrix) == 16
    orders = (FIG / "orders.csv").read_text().splitlines()
    assert len(orders) == 721 and orders[1] == "1,0.8333" and orders[-1] == "720,5.6667"
    named = (FIG / "named.csv").read_text().splitlines()
    assert named[1:] == ["697,5.6667,as listed,south east", "73,1.0000,cheapest first,north west"]
