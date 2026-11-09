"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/14-curvature.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("reads $-1.11$ instead of $-0.84$", "s02_second_derivative", "h = 1e-08:      -1.1102230246"),
    ("The best here is $h = 10^{-4}$", "s02_second_derivative", "h = 1e-04:      -0.8414709818  error 3.0e-09"),
    ("orders 1, 2 and 3 fall by about 4, 8 and 16", "s03_taylor", "order 3: [16.16"),
    ("order 1 falls by 8, and order 3 by 32", "s03_taylor", "order 1: [8.0, 8.0, 8.0]"),
    ("order 1 falls by 8, and order 3 by 32", "s03_taylor", "order 3: [31.99, 32.0, 32.0]"),
    ("Symmetric to $10^{-11}$", "s04_num_hess", "asymmetry: 1.11"),
    ("the gap to that result is $3\\times 10^{-6}$", "s04_num_hess", "gap: 2.55"),
    ("the error of second order by 8", "s05_quadratic_model", "8.00"),
    ("Eigenvalues $-1.62$ and $4.71$", "s06_curvature_along", "eigenvalues: [-1.6209  4.7116]"),
    ("By step 17 the gradient is under 0.05", "s08_saddle", "stops here, step 17: f = 1.000507"),
    ("reaches them by step 50", "s08_saddle", "step 50: f = 0.000000"),
    ("eigenvalues $-4$ and $2$", "s08_saddle", "[-4.  2.]"),
    ("by 1.2 each step", "s09_regimes", "multiplier -1.2"),
    ("the best here takes 361 steps", "s10_two_curvatures", "steps: 361"),
    ("shrinks by only 2\\% a step", "s10_two_curvatures", "shrinks by 0.98 a step"),
    ("with a gradient of exactly 0", "s12_newton_climbs", "|g| = 0.00e+00"),
    ("against 80 here", "s13_hvp", "2 for one product, 80 for"),
    ("against two million at a million weights", "s13_hvp", "2,000,000 gradients"),
    ("within $3\\times 10^{-4}$", "s14_top_curvature", "gap: 2.7e-04"),
    ("$2.2$ over it explodes", "s14_top_curvature", "factor 2.2 / top, 200 steps: 1.32e+31"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
