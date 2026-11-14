"""Every numerical answer in the solutions file, recomputed. The review simulations and the
checker run in seconds; bind.py reads the cached family and the longer run, so it is
`reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/evaluation/solutions/25-writing-a-paper.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True,
                         text=True, check=True)
    return " ".join(out.stdout.split())


def test_hand_answers():
    assert (round(2 * 0.227 * 0.773, 3), 2 * 0.25 * 0.75) == (0.351, 0.375)
    assert round(2 * 0.227 * 0.506, 3) == 0.230 and round(0.457 / 0.010, 1) == 45.7
    assert round((0.750 - 0.495) / 0.750, 2) == 0.34 and round((0.773 - 0.506) / 0.773, 2) == 0.35
    gaps = [(0.95 - 0.727, 0.95), (0.773 - 0.509, 0.773), (0.5 - 0.313, 0.5)]
    assert [round(g, 3) for g, _ in gaps] == [0.223, 0.264, 0.187]
    assert [round(100 * g / r) for g, r in gaps] == [23, 34, 37]
    assert round((1 / 3) / (1 + 1 / 3), 2) == 0.25
    for text in ("$2 \\times 0.227 \\times 0.506 = 0.230$", "$0.457/0.010 = 45.7$",
                 "$(0.773 - 0.506)/0.773 = 0.35$"):
        assert text in SOL, text


def test_scripts_fast():
    out = run("edge_cases.py")
    for text in ("a rate of 1e-3 1, 3", "widths 16--64 16, -64", "90\\% of them 90%",
                 "% 0.42 in a comment (none)"):
        assert text in out, text
    out = run("more_reviewers.py")
    for text in ("1 reviewers: rejected by the other 0.647", "3 reviewers: rejected by the other 0.509",
                 "5 reviewers: rejected by the other 0.432", "10 reviewers: rejected by the other 0.334",
                 "20 reviewers: rejected by the other 0.246"):
        assert text in out, text
    out = run("selective.py")
    for text in ("rate 0.050: rejected by the other 0.727", "rate 0.500: rejected by the other 0.313"):
        assert text in out, text
    out = run("uncertainty.py")
    for text in ("21 of 43 = 0.488 95% [0.333, 0.645]", "22 of 44 = 0.500 95% [0.346, 0.654]",
                 "203 of 401 = 0.506 95% [0.456, 0.556]", "80% power: 115",
                 "two committees: 253"):
        assert text in out, text
    out = run("weekend.py")
    for text in ("the published 0.495 fits 0.717", "the published 0.506 fits 0.706",
                 "fits shares [0.631, 0.775]", "committee correlation 0.55, rejected by the other "
                 "0.506, accepted in the true top 0.617", "true top 22.7%: 0.112",
                 "rejected by the other 0.378"):
        assert text in out, text
    out = run("macros.py")
    for text in ("\\newcommand{\\resFamilyExactShare}{0.49}",
                 "\\newcommand{\\resFamilyExactShareNineZeroZero}{0.44}",
                 "116 numeric values, 116 distinct macro names"):
        assert text in out, text
    for text in ("0.647 with one reviewer", "0.727 of accepted papers", "about 253 duplicated",
                 "From 0.631 to 0.775", "116 numeric values with 116 distinct names",
                 "0.112 of rejected papers"):
        assert text in SOL, text


@pytest.mark.reference
def test_bind():
    out = run("bind.py")
    assert "bound by the rule: 13 of 48 flagged after the rerun" in out
    assert "line 7 0.81 family/digits/curve/48" in out
    assert "13 of the 48 numbers" in SOL
