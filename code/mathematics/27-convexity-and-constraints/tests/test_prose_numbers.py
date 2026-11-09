"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/27-convexity-and-constraints.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("Five different ends on the curve, from $-0.94$ to 4.24", "s01_five_starts", "values +4.244  +0.622  -0.935"),
    ("Only the run from 0 finds the lowest point", "s01_five_starts", "ends at -4.435  -2.476  -0.496"),
    ("The bumpy curve and $xy$ fail", "s02_chord", "x y: not convex"),
    ("The product has a negative eigenvalue at two of three points", "s03_hessian", "Hessian eigenvalues [-2.  2.]"),
    ("The product has a negative eigenvalue at two of three points", "s03_hessian", "Hessian eigenvalues [-2.5  3.5]"),
    ("the Hessian at $(1, 1)$ has an eigenvalue 0", "s03_hessian", "at [1. 1.], Hessian eigenvalues [0. 4.]"),
    ("All three give $(1, 1)$, where $\\nabla f = (-4, -4)$", "s04_lagrange", "grad f = [-4. -4.]"),
    ("All three give $(1, 1)$", "s04_lagrange", "scipy.optimize.minimize: x = 1.0000, y = 1.0000, f = 6.0000"),
    ("here $-4$, and relaxing the budget by 0.01 lowers the best cost by 0.04", "s05_price",
     "lambda = -4.0000; moving c by 0.01 changes f* by -0.03993"),
    ("From the second, the farthest, at distance 3", "s06_circle", "stationary point (-1.0000, +0.0000), lambda +3.0000, squared distance 9.0000"),
    ("One point passes: $(1.5, 0.5)$, with only the budget active and its multiplier 1", "s07_kkt",
     "active ['x + y <= 2']: point [1.5 0.5], mu [1.], f = 0.5000"),
    ("two are the worst points of the triangle", "s08_sign", "point [0. 2.], mu [2. 6.], f = 5.0000"),
    ("two are the worst points of the triangle", "s08_sign", "point [0. 0.], mu [4. 2.], f = 5.0000"),
    ("$1.06 \\cdot 10^{-4}$ against $3.07 \\cdot 10^{-4}$", "s09_project", "sum 0.9671, loss 1.06e-04"),
    ("with a weight of $-0.04$ and a sum of 0.97", "s09_project", "-0.0393], sum 0.9671"),
    ("$1.06 \\cdot 10^{-4}$ against $3.07 \\cdot 10^{-4}$", "s09_project", "sum 1.0000, loss 3.07e-04"),
    ("agree to four digits", "s10_maxent", "scipy, no formula:  p = [0.0544 0.0788 0.1142 0.1654 0.2398 0.3475]"),
    ("has less entropy", "s10_maxent", "uniform on 3..6, mean 4.5: entropy 1.3863 nats"),
    ("reaches 0.5 at $\\mu = 1$, the KKT multiplier", "s11_dual", "largest 0.5000 at mu = 1.00"),
    ("The best feasible value is 0.2941. The dual's best is 0.15: a gap of 0.144", "s12_gap", "duality gap 0.1441"),
    ("the true answer, $0.96$", "s12_gap", "best 0.2941 at x = 0.9601"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
