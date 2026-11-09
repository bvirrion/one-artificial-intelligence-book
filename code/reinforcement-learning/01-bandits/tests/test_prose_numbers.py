"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / "parts/reinforcement-learning/01-bandits.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("earns 0.656 per pull", "s03_many_runs", "greedy, last 100 pulls:    0.656"),
    ("the 0.499 of a player", "s03_many_runs", "random arm, per pull:      0.499"),
    ("would pay 0.908", "s03_many_runs", "best arm, per pull:        0.908"),
    ("on 79\\,\\% of them", "s03_many_runs", "best arm never pulled:      0.790"),
    ("pays 0.619", "s02_greedy_once", "reward per pull: 0.619"),
    ("$0.908 - 0.499 = 0.409$", "s03_many_runs", "0.908"),
    ("0.0409 against 0.0418", "s05_epsilon_greedy", "0.0418"),
    ("0.0041 against 0.0128", "s05_epsilon_greedy", "0.0128"),
    ("a factor of 35 at the start and 4.7", "s12_auer_bound", "4.7"),
    ("tries one arm out of ten", "s11_guarded", "455.1         1.0"),
    ("25.8, 189.7, 1\\,829", "s16_long_run", "25.8    189.7   1829.0"),
    ("59\\,\\% of the time", "s17_one_seed", "won on 81 seeds of 200"),
    ("at 0.222 for a true 0.40", "s13_thompson", "mean 0.222"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_ratio_in_the_seed_failure():
    assert 1 - 81 / 200 == pytest.approx(0.595)
