"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/06-project-your-own-micro-framework.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("first scores 94.8\\,\\%", "s03_plain_list", "accuracy 0.948"),
    ("The second is at 100\\,\\%", "s03_plain_list", "accuracy 1.000"),
    ("$64\\cdot32+32+32\\cdot10+10 = 2410$", "s04_linear", "parameters: 2410"),
    ("gets to 1\\,000 and dies", "s05_cross_entropy", "no shift        nan"),
    ("At 0.1 the bug trains faster", "s09_no_zero", "lr 0.1  zero_grad False  loss at 100, 300, 1000:   0.297   0.003"),
    ("it stays at about 1.7", "s09_no_zero", "17.649   1.653   1.716"),
    ("Four entries where there are three", "s13_shared", "naive walk  4 entries"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_216_lines():
    assert "216 lines" in TEX
    assert len((ROOT / "code/lab/micro.py").read_text().splitlines()) == 216


def test_gaps_inside_limits():
    assert "seven orders of magnitude to spare" in TEX
    assert all(float(v) < 1e-16 for v in re.findall(r"difference ([\d.e+-]+)$", out("s11_acceptance"), re.M))
    assert float(re.findall(r"parameter difference ([\d.e+-]+)", out("s12_lockstep"))[-1]) < 1e-15


def test_speed_ratios():
    assert "a factor of about two when the arrays get big" in TEX and "About level on a small network" in TEX
    ratios = [float(v) for v in re.findall(r"ratio ([\d.]+)", out("s10_speed"))]
    assert 0.5 < ratios[0] < 1.6 and 1.3 < ratios[2] < 3.0


def test_table_message():
    assert "Ten random points catch exactly what one catches" in TEX
    rows = [line[24:].split() for line in out("s15_mutants").splitlines()[2:]]
    assert all(r[0] == r[1] for r in rows)
    assert sum(r[0] == "." and r[1] == "." for r in rows[1:]) == 5
    assert sum(r[2] == "." for r in rows[1:]) == 4
