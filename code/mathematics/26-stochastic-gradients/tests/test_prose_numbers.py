"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/26-stochastic-gradients.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("needs eight passes over the data to bring the loss within 0.01", "s01_full", "after  8 passes (  800,000 example gradients): excess loss 9.89e-03"),
    ("get there within a tenth of one pass", "s03_sgd", "after  0.1 of a pass ( 313 steps): excess 5.60e-03"),
    ("below 0.01 after 8 passes, $4 \\cdot 10^{-7}$ after 32", "s01_full", "excess loss 3.89e-07"),
    ("the best possible on this data, 0.2505", "s01_full", "best loss 0.2505, k = 10.06"),
    ("The mean matches to $10^{-14}$", "s02_one_example", "full gradient: 1.5e-14"),
    ("one in six points uphill", "s02_one_example", "pointing uphill 16%"),
    ("The median cosine is 0.19", "s02_one_example", "median 0.19"),
    ("0.011 after a twentieth of a pass, 157 steps", "s03_sgd", "after 0.05 of a pass ( 157 steps): excess 1.08e-02"),
    ("at about 0.006", "s03_sgd", "after  1.0 of a pass (3125 steps): excess 6.37e-03"),
    ("$4 \\cdot 0.2505 \\cdot 7.99 = 8.0$, as measured", "s04_variance", "B times it =   8.076"),
    ("The rate 0.1 sits at $6.8 \\cdot 10^{-3}$ whether it has run one pass or six", "s05_floor",
     "rate 0.1  : after 1 pass 6.4e-03, after 2 2.9e-03, mean over pass 6 6.8e-03"),
    ("at rate 0.01 the second pass is no better than the first", "s05_floor", "rate 0.01 : after 1 pass 4.6e-04, after 2 5.3e-04"),
    ("= 6.3 \\cdot 10^{-3}$, against $6.8 \\cdot 10^{-3}$ measured", "s05_floor", "predicted 6.3e-03"),
    ("to $2.9 \\cdot 10^{-4}$ after 16 passes", "s06_decreasing", "3.6e-04  2.9e-04"),
    ("The constant rate stays near $6 \\cdot 10^{-3}$", "s06_decreasing", "6.4e-03  2.9e-03  6.0e-03  8.8e-03  7.8e-03"),
    ("same excess as the full gradient, $2.9 \\cdot 10^{-4}$", "s01_full", "excess loss 2.94e-04"),
    ("jumps between 0.19 and 0.36 while the full loss sits at 0.253", "s07_last_batch",
     "0.206 0.294 0.202 0.342 0.193 0.360 0.237 0.269 0.205 0.345"),
    ("improved by 44\\% and then got 87\\% worse", "s07_last_batch", "0.342 0.193 0.360"),
    ("$\\sigma^2\\sqrt{2/B} = 0.063$", "s07_last_batch", "sd 0.0627"),
    ("At 512 the excess reaches $10^{186}$", "s08_summed", "excess after 300 steps 1.41e+186"),
    ("is the rate 1.536 on their mean", "s08_summed", "effective rate 1.536"),
    ("In order, it reaches 0.79 halfway through the pass", "s09_sorted", "0.00647  0.793  0.0795  0.0166"),
    ("targets average 0.28 in size against 1.70 overall", "s09_sorted", "mean |y| 1.70, over the 10,000 examples before halfway 0.28"),
    ("$\\|w\\|$ has shrunk from 3.42 to 2.00", "s09_sorted", "|w| halfway 2.00"),
    ("The full gradient gets there in 49 passes", "s10_full_wins", "after 49 passes"),
    ("SGD ends at $9.3 \\cdot 10^{-6}$", "s10_full_wins", "2.9e-01  1.5e-05  9.3e-06"),
    ("SGD leaves in a median of 81 steps", "s11_stationary", "median 81"),
    ("shallow minimum near $0.93$ and a deep one near $-1.06$", "s12_two_basins", "deep minimum near w = -1.058"),
    ("the runs spend 58\\% and 68\\% of their steps in the deep basin", "s12_two_basins", "share of steps spent there 0.58"),
    ("the runs spend 58\\% and 68\\% of their steps in the deep basin", "s12_two_basins", "share of steps spent there 0.68"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
