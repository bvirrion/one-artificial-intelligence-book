"""Each number the chapter quotes appears in the step output it came from."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
CLAIMS = [
    ("one earns a median of $-25.1$", "s06_hundred_runs", "-25.1"),
    ("the other earns $-50.8$", "s06_hundred_runs", "-50.8"),
    ("A first step off the edge costs $-113$", "s01_cliff", "-113.0"),
    ("in 13 moves", "s01_cliff", "best return from the start: -13.0"),
    ("From $-103.4$ to $-43.4$", "s03_sarsa", "-103.4"),
    ("From $-103.4$ to $-43.4$", "s03_sarsa", "-43.4"),
    ("19 moves, well away", "s04_sarsa_path", "19 moves"),
    ("13 moves, along the edge", "s05_q_learning", "13 moves"),
    ("falls to $-320.3$", "s07_epsilon", "-320.3"),
    ("Q-learning finds $-7$ in all 100 runs", "s12_random_behaviour", "-7.0    -7.0    -7.0"),
    ("near $-647$", "s12_random_behaviour", "-647.2"),
    ("$-4\\,286.6$", "s12_random_behaviour", "-4286.6"),
    ("$-2\\,153.7$", "s12_random_behaviour", "-2153.7"),
    ("24.681 against 28.377", "s09_conditions", "24.681"),
    ("reaching 1.568", "s09_conditions", "1.568"),
    ("$[-44.5, -39.5]$", "s10_slippery", "[-44.5, -39.5]"),
    ("$[-40.9, -36.7]$", "s10_slippery", "[-40.9, -36.7]"),
    ("from 14.201 at sweep 100 to 5.067", "s09_conditions", "14.201"),
    ("from 14.201 at sweep 100 to 5.067", "s09_conditions", "5.067"),
    ("stalls near 15", "s09_conditions", "14.996"),
    ("freezes near 56", "s09_conditions", "55.774"),
    ("the median goes from $-25.1$ to $-17$", "s11_decay", "-17.0"),
    ("Training medians of $-25.1$ and $-24.8$", "s14_fresh_draw", "-24.8"),
    ("reports $-10$", "s15_fall_ends", "-10.0"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")
