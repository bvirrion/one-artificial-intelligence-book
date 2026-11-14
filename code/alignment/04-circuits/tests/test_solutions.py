"""Every numerical answer in the solutions file, recomputed. Scripts that read cached weights are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/04-circuits.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_shares_of_exercise_1_and_the_problem():
    assert round((4.09 - 0.44) / (4.09 - 0.40), 3) == 0.989 and "3.65/3.69 = 0.989" in SOL
    assert round((4.09 - 3.68) / (4.09 - 0.40), 2) == 0.11 and "0.41/3.69 = 0.11" in SOL
    assert round((4.10 - 0.36) / (4.10 - 0.31), 3) == 0.987 and "3.74/3.79 = 0.987" in SOL
    assert round((4.32 - 0.39) / (4.32 - 0.31), 3) == 0.980 and "3.93/4.01 = 0.980" in SOL


def test_the_random_baseline_and_the_timid_logits():
    assert 1 / math.sqrt(64) == 0.125
    p = math.exp(5) / (math.exp(5) + 527)
    assert round(p, 2) == 0.22 and round(-math.log(p), 1) == 1.5
    assert round(345 / 348, 3) == 0.991 and "copies 0.991" in SOL
    assert round(0.349 / 2, 2) == 0.17


@pytest.mark.reference
def test_prev_offsets():
    out = run("prev_offsets.py")
    assert "text          head.0.0      0.16       0.40       0.19       0.10      0.14" in out
    assert "text          head.0.1      0.16       0.38       0.20       0.11      0.16" in out
    assert "random        head.0.0      0.24       0.28" in out and "random        head.0.1      0.23       0.27" in out


@pytest.mark.reference
def test_hand_sharp():
    rows = {tuple(r.split()[:2]): r.split()[2:] for r in run("hand_sharp.py").splitlines()[1:]}
    assert rows[("2", "20")] == ["6.47", "5.47"] and rows[("5", "20")][1] == "0.76"
    assert [rows[(s, "20")][1] for s in ("10", "20", "40")] == ["0.75"] * 3
    assert [rows[("20", k)][1] for k in ("5", "10", "40")] == ["2.39", "0.83", "1.28"]


@pytest.mark.reference
def test_ov_misses():
    out = run("ov_misses.py")
    assert "tokens copied (own logit on top): 345 of 512" in out
    assert "tokens never seen in training: 164, of them copied: 0" in out
    assert "of the 348 tokens seen in training, copied: 345" in out
    assert "seen but not copied: '#', '.', '`'" in out


@pytest.mark.reference
def test_anatomy():
    out = run("anatomy.py")
    for row in ("whole                  1.71      0.43    0.31       3.61",
                "circuit only           1.73      0.48    0.36       3.81",
                "circuit off            4.24      3.98    3.97       3.92",
                "all off                4.17      4.03    4.10       3.98",
                "circuit only           1.72      0.47    0.39       3.93",
                "circuit off            4.27      4.04    4.02       4.04",
                "all off                4.55      4.47    4.32       4.31"):
        assert row in out


@pytest.mark.reference
def test_seeds():
    out = run("seeds.py")
    assert "   0                1500                  0.38                 3.41" in out
    assert "   1                1500                  0.36                 3.40" in out
    assert "   2                1900                  0.38                 3.39" in out


@pytest.mark.reference
def test_share():
    out = run("share.py")
    assert "  second copy     6.28  3.68  3.43  3.32  3.28  3.22  3.21  3.17  3.16" in out
    assert "  first copy      6.28  3.68  3.42  3.30  3.25  3.19  3.18  3.14  3.14" in out
