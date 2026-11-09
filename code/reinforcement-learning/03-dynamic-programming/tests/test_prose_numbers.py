"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("By sweep 13 the best route", "s07_policy_first", "0.990                    13                   30"),
    ("for another 17 sweeps", "s07_policy_first", "30                  17"),
    ("$0.25 \\times 5 = 1.25$", "s01_backup", "square 15: 1.25"),
    ("124 sweeps, and within", "s02_sweeps", "124 sweeps"),
    ("about 40\\,\\% fewer sweeps", "s03_in_place", "124         77"),
    ("from 1.503 to 4.393", "s04_greedy", "start: 1.503 before, 4.393 after"),
    ("the start is worth 6.473", "s05_policy_iteration", "value at the start 6.473"),
    ("spent 1\\,232 sweeps on five rounds", "s05_policy_iteration", "5 rounds, 1232 sweeps"),
    ("in 30 sweeps against 1\\,232", "s06_value_iteration", "1232 sweeps; value iteration: 30 sweeps"),
    ("cap of 200 rounds on all five seeds", "s15_ties", "4                         200"),
    ("stops after 5", "s15_ties", "200                                 5"),
    ("$-0.01/(1 - 0.99) = -1$", "s11_hang", "gamma 0.99: -1.0"),
    ("worth 40.9 at 0.9", "s13_unmasked", "start 40.9"),
    ("value, 1.503, where the best policy reaches 4.394", "s14_mean", "true best value at the start: 4.394"),
    ("same 124", "s14_mean", "124 sweeps"),
    ("allows 204.552, and the real loss is 0.0009", "s10_early_stop", "204.552                           0.0009"),
    ("about 2\\,000 sweeps", "s08_contraction", "2019"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_ratios_in_the_prose():
    assert round(1 - 77 / 124, 2) == 0.38 and round(1 - 236 / 381, 2) == 0.38
    assert 2019 / 1877 == pytest.approx(1.076, abs=0.001) and 20278 / 18843 == pytest.approx(1.076, abs=0.001)
