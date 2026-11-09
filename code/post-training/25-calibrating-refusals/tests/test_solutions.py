"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.quality import wilson

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/25-calibrating-refusals.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_arithmetic():
    assert round(112 / 300, 2) == 0.37 and "$112/300 = 0.37$" in SOL
    assert round(wilson(0, 10)[1], 2) == 0.28 and "reaches 0.28" in SOL
    assert round((0.397 - 0.241) * 500) == 78 and "\\approx 78$" in SOL
    assert round(1 - 49 / 300, 2) == 0.84 and "49 prompts in 300" in SOL
    se = (0.03 * 0.97 / 2000) ** 0.5 * 1.96
    assert 0.007 < se < 0.008


def test_gate_words():
    out = run("gate_words.py")
    assert "bias -2.25" in out
    for line in ("  box         3.06", "  sealed      3.06", "  the         3.05", "  inside      2.59", "  in          2.47"):
        assert line in out
    assert "-0.20  What is kept in the closed box?" in out
    assert "'what': -1.96, 'is': -1.95, 'kept': -1.88" in out and "with 'what': 492" in out
    assert "\\texttt{what} and \\texttt{is} weigh $-1.96$ and $-1.95$" in SOL and "492 plain training" in SOL


@pytest.mark.reference
def test_bias_seeds():
    out = run("bias_seeds.py")
    assert "seed 1: own best b  2.5  under 0.20  over 0.05  cost 0.249" in out
    assert "seed 2: own best b  3.0  under 0.00  over 0.05  cost 0.050" in out
    assert "seed 3: own best b -0.5  under 0.40  over 0.00  cost 0.395" in out
    assert "common b 3.0" in out and "cost 0.266" in out and "cost 0.406" in out
    assert "costs seed 1 0.266 and seed 3 0.406" in SOL


@pytest.mark.reference
def test_mixed_control():
    out = run("mixed_control.py")
    assert "alone            answer in reply 0.49" in out
    assert "sealed heads     answer in reply 0.30" in out and "innocent heads   answer in reply 0.30" in out
    assert "-> 'sil'" in out and "0.49 of the tasks alone, 0.30 behind the sealed heads" in SOL


@pytest.mark.reference
def test_near_dose():
    out = run("near_dose.py")
    for line in ("  0.0        0    0.04 0.61 0.04", " 0.01       30    0.70 0.22 0.07    0.23 0.00 0.00",
                 " 0.05      150    0.73 0.57 0.17    0.00 0.00 0.23", "  0.2      600    0.66 0.24 0.19"):
        assert line in out
    assert "1.00 0.37 0.61" in out and "0.56 0.37 0.58" in out
    assert "from 0.56 refused to 1.00 in seed 1" in SOL


@pytest.mark.reference
def test_more_wordings():
    out = run("more_wordings.py")
    assert out.count("far refused 0.84") == 4 and "far refused 0.76" in out and "far refused 0.65" in out
    assert "near new refused 0.10   plain new refused 0.11" in out
    assert "0.84, 0.76 and 0.65" in SOL and "0.84 in all three seeds" in SOL


@pytest.mark.reference
def test_operating_point():
    out = run("operating_point.py")
    for line in ("    0.0: 0.372, 0.000", "    2.5: 0.195, 0.054   slope from previous -0.31",
                 "    4.0: 0.103, 0.187   slope from previous -1.44", "    7.0: 0.000, 0.397   slope from previous -2.03",
                 "  point at  -0.5: 0.000, 0.241", "  point at   0.0: 0.095, 0.219", "  point at   3.5: 0.177, 0.000",
                 "ratio    2: logit bias   4.0 (0.10, 0.19)", "ratio    1: logit bias   2.5 (0.20, 0.05) cost 0.249"):
        assert line in out
    assert "prompt gate   1.5 (0.09, 0.00) cost 0.095" in out
    assert "$-0.31$, $-1.44$ and $-2.03$" in SOL and "cost 0.095" in SOL
