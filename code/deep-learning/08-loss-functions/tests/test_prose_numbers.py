"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/08-loss-functions.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("At $z = -8$ squared error's gradient is $0.00067$", "s03_gradients", "0.00067   0.00067"),
    ("reaches 90\\,\\% in 50 steps", "s04_bad_start", "step   50  test accuracy 0.909"),
    ("where it started after 1\\,000", "s04_bad_start", "step 1000  test accuracy 0.108"),
    ("gives 1\\,000 and a clean gradient", "s06_log_softmax_nan", "cross_entropy: 1000.0 gradient: [[1.0, -1.0]]"),
    ("an infinite loss and a \\texttt{nan} gradient", "s06_log_softmax_nan", "inf"),
    ("infinities in most entries from $\\times100$ on", "s07_log_sum_exp", "423 of 640"),
    ("the gradient column at $-50$: it is zero to the digits printed", "s08_bce", "50.0000        -0.0000       50.0000"),
    ("clipped at 100", "s08_bce", "100.0000        -0.0000      200.0000"),
    ("it stops above 1.46", "s13_softmax_twice", "= 1.46"),
    ("65.5\\,\\% against 97.0\\,\\% at step 100", "s13_softmax_twice", "0.655"),
    ("65.5\\,\\% against 97.0\\,\\% at step 100", "s13_softmax_twice", "0.970"),
    ("One gives five times the loss", "s14_targets", "1.1977242231369019"),
    ("one gives a negative loss", "s14_targets", "-0.2395448386669159"),
    ("to the digits printed", "s09_reduction", "reduction sum   lr 0.00781  test accuracy 0.977  test loss 0.102"),
    ("scores about what chance does", "s09_reduction", "reduction sum   lr 0.50000  test accuracy 0.076"),
    ("from 1 to 1.89", "s10_outliers", "1.892"),
    ("confidence ends at 0.973", "s12_overconfident", "0.973"),
    ("stays at about 0.947", "s12_overconfident", "0.947"),
    ("two or three points", "s05_normal_start", "test accuracy 0.832"),
    ("two or three points", "s05_normal_start", "test accuracy 0.804"),
    ("half the squared error's gradient", "s11_gaussian", "-0.7"),
    ("far from $\\ln 10$", "s01_first_loss", "ln 10 = 2.3026"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_noise_is_recovered_at_four_of_five_points():
    rows = re.findall(r"learned sigma ([\d.]+)  true sigma ([\d.]+)", out("s11_gaussian"))
    gaps = sorted(abs(float(a) - float(b)) for a, b in rows)
    assert "within 0.02 at four of the five points" in TEX and "furthest off at $x=1$" in TEX
    assert len(gaps) == 5 and gaps[3] < 0.02 < gaps[4]
    assert abs(float(rows[-1][0]) - float(rows[-1][1])) == pytest.approx(gaps[4])
