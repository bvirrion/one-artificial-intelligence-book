"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/15-adaboost-and-gradient-boosting.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("it gets 39 percent wrong", "s03_rounds", "     1        0.393        0.393"),
    ("none of the training rows wrong and 2.5 percent", "s03_rounds", "   400        0.466        0.000       0.025"),
    ("the best rule cuts at 2.5", "s01_stump", "x <= 2.5 gives +1, weighted error 0.20"),
    ("the cut at 6.0 lies past every point", "s01_stump", "x <= 6.0 gives +1, weighted error 0.20"),
    ("holds half of all the weight", "s02_by_hand", "weights [0.125, 0.125, 0.125, 0.125, 0.5]"),
    ("vote of 0.02 and shrinks the loss by two parts in ten thousand", "s04_alpha", "0.02000            0.99980"),
    ("come to hold 32 percent of the weight", "s05_noise", "  1000                  0.323"),
    ("lowest near 50 rounds, 0.062, and climbs to 0.084", "s05_noise", "0.109       0.062"),
    ("to 1.67 after 500 trees", "s06_residuals", "   500      0.743     1.674"),
    ("test log-loss 0.174, test accuracy 0.934", "s07_logistic", "test log-loss 0.174, test accuracy 0.934"),
    ("0.68 after the first, 1.56 by the 26th", "s08_wrong_sign", "[0.68, 0.794, 0.936, 1.11, 1.318, 1.563]"),
    ("A rate of 1 is best at 113 rounds, with 3.23", "s09_rates", " 1.00          3.229       113"),
    ("A rate of 0.1 reaches 1.62, at 1\\,456 rounds", "s09_rates", " 0.10          1.616      1456"),
    ("reaches 1.67 at round 1\\,993", "s09_rates", " 0.03          1.674      1993"),
    ("training error stays at 25.2", "s10_rate_two", "rate 2.0: training MSE [25.2, 25.2"),
    ("grows without bound", "s10_rate_two", "613.2, 876.7]"),
    ("Validation picks round 307, and the test error there is 2.062", "s11_early_stop", "round 307, validation MSE 2.021, test MSE 2.062"),
    ("round 302 and 2.061", "s11_early_stop", "round 302, test MSE 2.061"),
    ("1.556 against 1.616", "s12_subsample", "      0.5          1.556      1500"),
    ("Identical to $10^{-9}$ for 192 rounds", "s13_sklearn", "first 192 rounds of 300"),
    ("at 400 rounds it allows 3.3 percent and the run has 0", "s14_bound", "   400        0.000         0.0329"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
