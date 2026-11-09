"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/07-the-singular-value-decomposition.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("The longest stretch is 2.379 and the shortest is 1.261", "s01_circle", "longest stretch: 2.379"),
    ("The longest stretch is 2.379 and the shortest is 1.261", "s01_circle", "shortest stretch: 1.261"),
    ("the sweep's 39.7 degrees", "s02_svd", "first row of Vh, as an angle: 39.69"),
    ("It misses $A$ by 2.78", "s04_transposed", "largest gap to A: 2.7815"),
    ("the default \\texttt{U} is 200 MB", "s06_full_matrices", "full U (5000, 5000): 200.0 MB"),
    ("gives $3.5\\times 10^{-16}$", "s07_rank", "3.46562519e-16"),
    ("the default says rank 4", "s07_rank", "rank 4"),
    ("A tolerance chosen for the data says rank 3", "s07_rank", "rank with tol=1e-8: 3"),
    ("the fourth is NaN", "s08_squaring", "by eig:  [1.00000000e+00 1.00000000e-03 9.99331937e-08            nan]"),
    ("One piece holds 68\\% of the squares", "s09_pieces", "share kept 0.678"),
    ("50 pieces, 94\\%", "s09_pieces", "k =  50: error    219.2, tail of S    219.2, share kept 0.937"),
    ("19.8014 against 19.7716", "s10_eckart_young", "19.801354"),
    ("None of the 2\\,000 wins", "s10_eckart_young", "how many beat the truncation: 0"),
    ("The third singular value is $7\\times 10^{-16}$", "s12_pinv", "6.88542385e-16"),
    ("The coefficients fall from $3\\times 10^7$ to 6", "s13_cutoff", "3.030e+07"),
    ("lowest at $10^{-6}$", "s13_cutoff", "1e-06    11   4.777e-04         5.798e+00               1.215e-04"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
