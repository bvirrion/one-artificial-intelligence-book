"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("reaches an error of 0.037 where the first stays at 0.193", "s05_td", "TD(0)                          0.128       0.037"),
    ("reaches an error of 0.037 where the first stays at 0.193", "s05_td", "0.187       0.193"),
    ("0.096 against 0.183", "s06_sweep", "MC       0.04      0.183"),
    ("0.096 against 0.183", "s06_sweep", "TD       0.15      0.096"),
    ("0.036 against 0.076", "s06_sweep", "TD       0.05      0.175       0.036"),
    ("0.036 against 0.076", "s06_sweep", "MC       0.02      0.199       0.076"),
    ("These reach 122", "s13_terminal", "122.7"),
    ("the error is 0.325 at each checkpoint", "s14_big_step", "1.00  0.325  0.325  0.325  0.325  0.325          0.325"),
    ("TD reaches 9.948", "s15_endless", "[9.948 9.948]"),
    ("variance is 9 times smaller", "s07_targets", "variance 0.0278"),
    ("0.3 too high gives a target 0.298 too high", "s08_poor_table", "bias +0.2979"),
    ("the variance reaches 0.218", "s08_poor_table", "variance 0.2177"),
    ("at 0 and 0.75", "s09_batch", "batch Monte Carlo: V(A) = 0.0000"),
    ("is 0.166, at $n = 2$", "s10_n_step", "2   0.474  0.411  0.305  0.166"),
    ("the error is 14.664", "s11_forward", "0.20    1.0   14.664"),
    ("visits its busiest state 13 times", "s11_forward", "median 13"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_ratios_in_the_prose():
    assert round(0.25 / 0.0278) == 9
    assert 0.2 * 13 == pytest.approx(2.6)
    assert round(1 - 0.2466 / 0.2781, 2) == 0.11 and round(1 - 0.1089 / 0.1310, 2) == 0.17
