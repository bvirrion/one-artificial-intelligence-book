"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/11-gradients.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("A gradient of exactly 0", "s03_aliasing", "gradient: [0. 0. 0. 0. 0.]"),
    ("The gradient is 50\\,000 and 150\\,000", "s04_integers", "[ 50000. 150000.]"),
    ("the nudge up rounds back to 1, and the nudge down rounds to 0", "s04_integers", "nudged up: [1 2]  nudged down: [0 2]"),
    ("Agreement to about $3\\times 10^{-11}$", "s05_by_hand", "gap: 2.98"),
    ("The error falls by about 4", "s06_additive", "error fell by 4.03"),
    ("marked at 8.3 degrees", "s07_directions", "angle: 8.3"),
    ("Its height is the gradient's length, 4.04", "s07_directions", "length: 4.0424"),
    ("None beats it", "s08_fastest", "how many beat it: 0"),
    ("moves from 45 to 90 degrees", "s11_units", "direction on the ground: 45.0 degrees"),
    ("moves from 45 to 90 degrees", "s11_units", "direction on the ground: 90.0 degrees"),
    ("changes the value by 0.5", "s12_no_rule", "step (1e-06, 1e-06): change 0.500"),
    ("They agree to $7\\times 10^{-12}$", "s13_loss", "gap to nudging: 7.37"),
    ("20\\,000 for 10\\,000 inputs", "s13_loss", "10000 inputs:  20000 evaluations"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
