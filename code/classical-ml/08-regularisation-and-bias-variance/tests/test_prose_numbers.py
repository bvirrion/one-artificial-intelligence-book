"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/08-regularisation-and-bias-variance.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("has a coefficient of 410 and a test error of 0.23", "s01_explode", "largest coefficient 410"),
    ("falls to 3.4 and the test error to 0.08", "s02_ridge", "1e-02       3.4    0.0228    0.0800"),
    ("printed 0.2249 against a direct measurement of 0.2252", "s11_across", "0.2249    0.2252"),
    ("a test error twenty times the training error", "s01_explode", "training error 0.0113  test error 0.2301"),
    ("Least squares is unmoved", "s03_units", "least squares: largest change in a prediction 0.000000"),
    ("Ridge moves", "s03_units", "ridge:         largest change in a prediction 0.075392"),
    ("is 1.6 short", "s04_intercept", "intercept   98.37"),
    ("ten times as large", "s04_intercept", "0.9918"),
    ("Eight coefficients are small, and none is zero", "s05_subgradient", "exactly zero: 0  below 0.01: 8"),
    ("Eight exact zeros", "s06_coordinate", "exactly zero: 8"),
    ("The lasso's best test error, 2.80", "s07_wide", "test   2.80  nonzero 33  true found 5"),
    ("ridge's 16.58", "s07_wide", "test  16.58"),
    ("Their sum is smallest near 3", "s11_across", "3e+00"),
    ("The same coefficients, and the same zeros", "s12_sklearn", "zeros 8 and 8"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_sum_is_smallest_at_three_and_columns_agree():
    rows = [r.split() for r in (OUT / "s11_across.txt").read_text(encoding="utf8").splitlines()[3:]]
    sums = [float(r[3]) for r in rows]
    assert rows[sums.index(min(sums))][0] == "3e+00"
    assert all(abs(float(r[3]) - float(r[4])) < 0.0012 for r in rows)
