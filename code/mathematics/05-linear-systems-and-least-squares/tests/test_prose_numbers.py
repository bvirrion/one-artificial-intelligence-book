"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/05-linear-systems-and-least-squares.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("its residual is $10^{14}$ times smaller", "s03_solve_or_inv", "solve                 4.44e-16"),
    ("its residual is $10^{14}$ times smaller", "s03_solve_or_inv", "inv                   5.39e-02"),
    ("its $x$ is off by 0.7", "s03_solve_or_inv", "6.96e-01"),
    ("about $\\pm 5 \\times 10^{11}$", "s06_nudge", "x: [-4.99955554e+11  4.99955554e+11]"),
    ("it halves when the nudge doubles", "s06_nudge", "[-2.49977777e+11  2.49977777e+11]"),
    ("a rank of 2", "s06_nudge", "rank: 2"),
    ("about $10^{-13}$", "s10_line", "X.T @ r: [ 3.37507799e-14 -1.52766688e-13]"),
    ("mean of the residuals is now 0.41", "s11_no_intercept", "mean of the residual: 0.4118"),
    ("from 0.75 to 1.01", "s11_no_intercept", "slope: [1.007756]"),
    ("from 0.75 to 1.01", "s11_no_intercept", "[1.757471 0.752336]"),
    ("the residual is 7.0476 each time", "s12_duplicate", "residual 7.0476"),
    ("An exact copy happens to raise", "s12_duplicate", "normal equations: Singular matrix"),
    ("print meaningless coefficients", "s12_duplicate", "normal equations: [ 1.75747115  1.01651092 -0.79252415]"),
    ("its trace equals the rank", "s13_projection_matrix", "trace of P: 2.0  rank of X: 2"),
    ("further from the truth than at degree 2", "s14_polynomial", "degree 15: error on the 20 points 0.043; off the true curve 0.483"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
