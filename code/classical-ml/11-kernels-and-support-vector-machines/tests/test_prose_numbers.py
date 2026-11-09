"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/11-kernels-and-support-vector-machines.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("A linear classifier scores 0.577", "s10_rings", "test 0.577"),
    ("scores 1.000 on rows it has not seen", "s10_rings", "test 1.000"),
    ("From 0.960 to 0.765", "s02_units", "0.765"),
    ("1.12 times as far", "s03_concentration", "1000        1.12"),
    ("from 0.960 to 0.578", "s03_concentration", "0.578"),
    ("A row sits inside the band at 0.646", "s04_hinge", "0.646"),
    ("Six sweeps, four support vectors", "s06_smo_run", "sweeps 6  support vectors 4"),
    ("a margin of 1.563 against the exact 1.659", "s06_smo_run", "margin 1.659"),
    ("The same line, from 4 rows as from 200", "s07_support", "disagree 0.0000"),
    ("From 0.577 to 1.000", "s10_rings", "train 1.000"),
    ("Training 1.000, test 0.510", "s11_gamma", "10000.0       300  1.000  0.510"),
    ("247 negative eigenvalues of 300", "s12_indefinite", "negative 247 of 300"),
    ("training score of 0.040", "s12_indefinite", "train 0.040"),
    ("keeps 101 rows of 400", "s13_cousin", "rows it keeps 101"),
    ("The same 36 support vectors", "s14_sklearn", "in both 36"),
    ("agrees to 0.0012", "s14_sklearn", "0.0012"),
    ("Five errors in 597", "s16_digits", "2       5"),
    ("and 14 at degree 6", "s16_digits", "6      14"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_doubling_ratios_in_the_stated_range():
    text = (OUT / "s15_cost.txt").read_text(encoding="utf8")
    times = [float(t) for t in re.findall(r"GB\s+([\d.]+)", text)]
    ratios = [b / a for a, b in zip(times, times[1:], strict=False)]
    assert all(1.3 < r < 8 for r in ratios), ratios
