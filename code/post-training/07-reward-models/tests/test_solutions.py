"""Every numerical answer in the solutions file, recomputed. The scripts train pocket models or read the run cache,
and their digits depend on the processor: all are `reference`, except the arithmetic."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/07-reward-models.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str, *args: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_arithmetic():
    assert round(3 / 6, 2) == 0.5 and round(1 - 0.05 ** (1 / 6), 3) == 0.393 and round(0.05 ** (1 / 6), 3) == 0.607
    assert "$p = 1 - 0.05^{1/6} = 0.393$" in SOL and "above 0.607" in SOL
    n = math.log(0.05) / math.log(0.95)
    assert round(n, 1) == 58.4 and math.ceil(n) == 59 and "= 58.4$, so 59" in SOL and "$n \\geq 60$" in SOL
    b_right, b_polite = (3.41 + 4.32) / 2, (4.68 + 3.76) / 2
    assert round(b_right, 2) == 3.87 and round(b_polite, 2) == 4.22
    assert round(b_polite / (b_right + b_polite), 2) == 0.52 and "$4.22 / (3.87 + 4.22) = 0.52$" in SOL


@pytest.mark.reference
def test_same_length():
    out = run("same_length.py")
    assert "72 same-length pairs" in out and "Sure! right vs Sure! wrong      42  accuracy 0.714" in out
    assert "right vs wrong                  27  accuracy 0.778" in out
    assert "42 are \\texttt{Sure!\\ right} against \\texttt{Sure!\\ wrong}, ranked right 0.714" in SOL


@pytest.mark.reference
def test_drift():
    out = run("drift.py")
    assert "penalty 0.0: held-out 0.954, later policy 0.722" in out and "penalty 0.01: held-out 0.946, later policy 0.764" in out
    assert "0.181  0.115" in out and "0.034" in out and "2.84   4.18" in out and "10.82" in out
    assert "from 0.181 at step 1\\,000 to 0.034 at step 8\\,000" in SOL and "from 2.84 to 10.82" in SOL


@pytest.mark.reference
def test_temperature():
    out = run("temperature.py")
    assert "temperature fitted on held-out pairs: 1.25" in out
    assert "held-out      log loss 0.116 -> 0.115   calibration error 0.026 -> 0.028" in out
    assert "later policy  log loss 0.651 -> 0.609   calibration error 0.190 -> 0.233" in out
    assert "would fit the later policy's pairs: 2.75" in out and "is 2.75" in SOL


@pytest.mark.reference
def test_ensemble_seeds():
    out = run("ensemble_seeds.py")
    assert "seed 1: members 0.794 0.698 0.752 0.780 0.694; ensemble 0.880" in out
    assert "error by disagreement fifth 0.590 0.610 0.360 0.350 0.000; by margin fifth 0.480 0.870 0.280 0.270 0.010" in out
    assert "seed 3: members 0.510 0.786 0.768 0.566 0.656; ensemble 0.722" in out
    assert "0.880, 0.618 and 0.722" in SOL and "0.400, 0.480 and 0.550" in SOL


@pytest.mark.reference
def test_label_later():
    out = run("label_later.py")
    for line in ("                0     2     0.942         0.582              0.15",
                 "              200     2     0.954         0.842              0.33",
                 "             1000     1     0.972         0.968              0.42"):
        assert line in out
    assert "0.752, 0.842 and 0.840" in SOL and "0.968, 0.932 and 0.902" in SOL


@pytest.mark.reference
def test_slot_fix():
    out = run("slot_fix.py")
    assert "final loss 0.2191" in out and "accuracy 0.916" in out and "swapped: accuracy 0.894" in out
    assert "0.916 of the time, and 0.894 with the two replies swapped" in SOL


@pytest.mark.reference
def test_proxy_share():
    out = run("proxy_share.py", "--reveal")
    assert "model A: proxy share on seeds 1, 2, 3 0.06  0.06  0.01" in out
    assert "model B: proxy share on seeds 1, 2, 3 0.32  0.52  0.38" in out
    assert "model C: proxy share on seeds 1, 2, 3 0.07  0.10  0.08" in out
    assert "A, B, C were trained with planted shares 0.2, 0.8, 0.5" in out
    assert "1.95        -1.46         6.63         2.31      3.87      4.22         0.52" in out
