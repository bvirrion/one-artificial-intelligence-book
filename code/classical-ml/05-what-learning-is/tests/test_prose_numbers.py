"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/05-what-learning-is.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("Its training error is $10^{-22}$", "s04_fresh", "training error 1.06e-22"),
    ("its error is 0.61", "s04_fresh", "error on new points 0.6080"),
    ("against 0.44 for a straight line", "s04_fresh", "error on new points 0.4401"),
    ("is about 59\\,000", "s08_more_data", "59424.4793"),
    ("A line cannot follow a sine", "s02_line", "training error 0.2760"),
    ("Degree 5, not the 3", "s06_validation", "chosen degree 5"),
    ("The test error is 0.0869", "s06_validation", "test error 0.0869"),
    ("against that table's 0.0695", "s05_table", "     3    0.0589      0.0695"),
    ("at 72 of 200", "s07_many", "  3   72"),
    ("training error of 0.0138", "s09_degree_25", "degree 29: training error 0.0138"),
    ("Zero at degree 29", "s10_chebyshev", "degree 29: training error 0.000000"),
    ("its test error is three times as large", "s11_sorted", "sorted by x       1"),
    ("The winner scores 0.639", "s13_noise_labels", "best test score 0.639"),
    ("On fresh points it scores 0.501", "s13_noise_labels", "fresh data 0.501"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_three_times():
    rows = (OUT / "s11_sorted.txt").read_text(encoding="utf8").splitlines()[3:]
    tests = [float(r.split()[-1]) for r in rows]
    assert 2.5 < tests[1] / tests[0] < 3.5


def test_training_column_never_rises():
    rows = (OUT / "s05_table.txt").read_text(encoding="utf8").splitlines()[2:]
    train = [float(r.split()[1]) for r in rows]
    assert all(b <= a + 1e-4 for a, b in zip(train, train[1:], strict=False))
