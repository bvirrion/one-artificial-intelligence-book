"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/12-the-chain-rule-on-graphs.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("Close to 24 and 12", "s02_slopes", "slope in w: 24.0000000"),
    ("Exactly 24.0", "s03_chain_rule", "chain rule: 24.0"),
    ("24 for $w$, 12 for $b$", "s06_backward", "'w': 24.0, 'b': 12.0"),
    ("$\\partial L/\\partial x = 36$ and $\\partial L/\\partial y = -12$", "s06_backward", "'x': 36.0, 'y': -12.0"),
    ("Slopes of 12 and 6", "s07_overwrite", "backward: {'w': 12.0, 'b': 6.0"),
    ("The loss goes from 36 to 0", "s08_trains_anyway", "step 40  w 0.6000  b -0.2000  loss 0.000000"),
    ("All three methods agree on $-4$", "s09_diamond", "backward: -4.0"),
    ("The backward sweep says $+2$", "s10_diamond_overwrite", "backward: 2.0"),
    ("Again $+2$", "s11_depth_first", "backward: 2.0"),
    ("costs 4\\,002 visits and finite differences 4\\,002\\,000", "s12_counts", "4002000     2003001        4002"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_figure_numbers_of_the_graph():
    for value in ("$w = 3$", "$u = 6$", "$v = 7$", "$e = 6$", "$L = 36$"):
        assert value in TEX
    out = (OUT / "s06_backward.txt").read_text(encoding="utf8")
    assert "'u': 12.0, 'v': 12.0, 'e': 12.0, 'L': 1.0" in out


def test_slope_of_the_chart():
    assert 2 * 1000 * (2 * 1000 + 1) == 4_002_000 and 2 * (2 * 1000 + 1) == 4002
