"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("for a value of 4.500", "s04_rollouts", "gamma 0.9: 4.500"),
    ("for a value of 6.524", "s04_rollouts", "gamma 0.99: 6.524"),
    ("$0.9^{12} \\times 5 = 1.412$", "s03_return", "G_0 = 1.412"),
    ("$0.99^{12} \\times 5 = 4.432$", "s03_return", "G_0 = 4.432"),
    ("the mean falls to 3.093", "s05_slip", "mean 3.093"),
    ("About 60\\,\\% of the episodes", "s05_slip", " 3.348       5999"),
    ("The largest return, 3.348", "s04_rollouts", "gamma 0.9: 3.348"),
    ("145.89 standard errors", "s12_wrong_power", "145.89 standard errors"),
    ("$4.938 \\times 0.99 = 4.888$", "s12_wrong_power", "solve 4.938, rollouts 4.888"),
    ("looks worth 3.917", "s13_time_limit", "3.917"),
    ("the true value is 6.469", "s13_time_limit", "6.469"),
    ("looks worth 0.007", "s13_time_limit", "0.007"),
    ("only 4.856 against 4.938", "s13_time_limit", "4.856"),
    ("Policy (0, 1, 0, 0) is best", "s10_all_policies", "best in each state: [(0, 1, 0, 0), (0, 1, 0, 0)"),
    ("all 1\\,000 problems", "s10_all_policies", "1000 of 1000"),
    ("swap at $\\gamma = 0.9455$", "s11_two_prizes", "crossing, no slip: 0.9455"),
    ("moves it to 0.9500", "s11_two_prizes", "crossing, slip 0.1: 0.9500"),
    ("With the key bit: 0.590", "s14_hidden_key", "0.590"),
    ("does better at 0.159", "s14_hidden_key", "0.159"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
