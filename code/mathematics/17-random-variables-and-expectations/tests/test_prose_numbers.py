"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/17-random-variables-and-expectations.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("$1/6$ against 0.1668", "s01_function", "1/6       0.1668"),
    ("Ten rows give 7.5, and a million give 7.0025", "s02_expectation", "7.0025"),
    ("Ten rows give 7.5, and a million give 7.0025", "s02_expectation", "      10 rows: 7.5000"),
    ("15.17 against 12.26", "s04_product", "E[xx] 15.1749   E[x] E[x] 12.2608"),
    ("Two reports: 1.25 and 1.00", "s05_ratios", "the mean of the ratios: 1.25"),
    ("Two reports: 1.25 and 1.00", "s05_ratios", "the ratio of the means: 1.00"),
    ("0.5491 against $1/E[x]$ at 0.4999", "s05_ratios", "E[1/x] 0.5491   1/E[x] 0.4999"),
    ("4.3356 against $E[x]^2$ at 4.0022", "s05_ratios", "E[x^2] 4.3356   E[x]^2 4.0022"),
    ("1.25 or 1.667", "s06_variance", "np.var on four numbers: 1.25  with ddof=1: 1.666"),
    ("PyTorch gives 1.667", "s06_variance", "torch.var on the same four: 1.666"),
    ("3.60 against 2.00", "s07_covariance", "Var(x + y) 3.6029   Var x + Var y 2.0012"),
    ("the covariance of 0.80", "s07_covariance", "Cov(x, y) 0.8008"),
    ("variance near $d = 100$", "s07_covariance", "variance 99.9"),
    ("right 0.6 of the time", "s09_categorical", "right with probability 0.6"),
    ("right 0.46 of the time", "s09_categorical", "right with probability 0.46"),
    ("$P(0)$ is 0.0495", "s11_waiting", "P(0) 0.0495"),
    ("The heights are near 10 and add to 50", "s12_density", "the heights add to: 50.0"),
    ("0.2003 of the rows, not 10.02", "s12_density", "0.2003  which is not 10.02"),
    ("from 24 to 53 and back to 32", "s13_heavy_tail", "23.737"),
    ("from 24 to 53 and back to 32", "s13_heavy_tail", "52.672"),
    ("from 24 to 53 and back to 32", "s13_heavy_tail", "32.594"),
    ("One value is 6\\% of the total", "s13_heavy_tail", "6% of the total"),
    ("The mean is 0.3335 against 0.3333", "s14_inverse", "mean 0.3335"),
    ("0.2229 against 0.2231", "s14_inverse", "P(> 0.5) 0.2229"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
