"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/25-gradient-descent-and-conditioning.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("Gradient descent reaches it in 46 steps in the first", "s04_rate", "k =  10, rate 2/(k+1): start (1, 1)    46"),
    ("stretched ten times more, it needs 461", "s04_rate", "k = 100, rate 2/(k+1): start (1, 1)   461"),
    ("The fixed rate turns by 143 degrees each step, the line search by exactly 90", "s02_angles", "[143.13 143.13"),
    ("The fixed rate turns by 143 degrees each step, the line search by exactly 90", "s02_angles", "[90. 90. 90. 90.]"),
    ("five steps ten times better than the fixed rate", "s02_angles", "fixed 12.7709   line search 1.2659"),
    ("infinite at step 873, NaN at step 1\\,747", "s03_too_high", "first inf at step 873   first nan at step 1747"),
    ("would report 230 steps", "s04_rate", "k = 100, rate     1/k: start (1, 1)   687 steps   start (0.01, 1)   230"),
    ("That is 46 at $k = 10$ and 461 at $k = 100$, as measured", "s04_rate", "start (0.01, 1)   461"),
    ("Measured and predicted agree to six digits", "s05_rotated", "0.980198   (k - 1) / (k + 1) = 0.980198"),
    ("$k = 1.28$, and 8 steps", "s06_least_squares", "k = 1.279"),
    ("$k = 1.28$, and 8 steps", "s06_least_squares", "converged in 8 steps"),
    ("The loss falls from 19\\,594 to 104.7 in one step", "s07_units", "step      1: loss   104.7361"),
    ("The best is 0.82.", "s07_units", "best: loss 0.8231"),
    ("with curvatures 0.16 and 0.004", "s07_units", "[3.70416994e-03 1.58344361e-01"),
    ("the condition number is $2.6 \\cdot 10^{12}$", "s07_units", "k = 2.64e+12"),
    ("$k = 1.04$. Five steps", "s08_scaled", "k = 1.036   converged in 5 steps"),
    ("Scaled: $k = 212$, 1\\,127 steps", "s09_correlated", "k =  211.71   converged in 1127 steps"),
    ("Whitened: $k = 1$, one step", "s09_correlated", "k =    1.00   converged in 1 steps"),
    ("The rule stops at step 149 with a loss 0.0001 above the optimum", "s10_stopping",
     "stopped at step 149: loss 0.989866   best 0.989761"),
    ("the weights are 0.105 away", "s10_stopping", "distance 0.1054"),
    ("the weights differ by 0.15 where the optimum's differ by 0.30", "s10_stopping", "w = [0.9454 1.0981]"),
    ("0.002 takes 10\\,373 steps", "s11_rosenbrock", "fixed rate 0.002: steps to f < 1e-8: 10373"),
    ("The line search takes 9\\,128 steps", "s11_rosenbrock", "backtracking: 9128 steps, 18264 evaluations"),
    ("with $f$ stuck at 0.18", "s11_rosenbrock", "fixed rate 0.0025: steps to f < 1e-8: None   f at the end 1.79e-01"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
