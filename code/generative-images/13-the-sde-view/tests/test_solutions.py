"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_arithmetic():
    assert [round(math.sqrt(2 / n), 3) for n in (8, 128, 1024)] == [0.5, 0.125, 0.044]
    assert [round(math.sqrt(2 * n / math.pi), 2) for n in (8, 128)] == [2.26, 9.03]
    t = (0.5, 1.0, 2.0)
    assert [round(2 * math.exp(-s), 4) for s in t] == [1.2131, 0.7358, 0.2707]
    assert [round(1 - math.exp(-2 * s), 4) for s in t] == [0.6321, 0.8647, 0.9817]
    assert round(0.7414 - 0.7358, 4) == 0.0056 and round(math.sqrt(0.86 / 100000), 3) == 0.003
    assert round(math.exp(-2.5435), 4) == 0.0786 and round(math.exp(-2.5375), 4) == 0.0791
    assert round(2.5350 - 2.5375, 4) == -0.0025 and round(2.5435 - 2.5375, 4) == 0.006
    assert round(math.log(0.0833 / 0.0267) / math.log(3), 2) == 1.04
    assert round(math.sqrt(math.exp(-(0.1 + 9.95))), 4) == 0.0066
    q = 0.5244005127080407  # the 0.7 quantile of N(0, 1)
    assert round(q, 3) == 0.524


@pytest.mark.reference
def test_fast_exercises():
    text = run("strong_error.py")
    assert "n  16: strong error, OU 0.0233, geometric 0.1493; orders 1.04, 0.52" in text
    assert "n 128: strong error, OU 0.0027, geometric 0.0511; orders 1.06, 0.53" in text
    text = run("likelihood_steps.py")
    assert "   10 steps: mean gap +0.2321" in text and "  100 steps: mean gap +0.0267" in text
    assert " 3000 steps: mean gap +0.0009, median |gap| 0.0017" in text


@pytest.mark.reference
def test_sampler_exercises():
    text = run("ve_reverse.py")
    assert "VE SDE, 1000 steps: left share 0.699 (truth 0.700), mean -0.246 (truth -0.250), L1 0.025" in text
    assert "VE ODE,  100 steps: left share 0.708 (truth 0.700), mean -0.252 (truth -0.250), L1 0.106" in text
    text = run("score_error.py")
    assert "times 1.2 SDE: left share 0.740 (truth 0.700), mean -0.346 (truth -0.250), L1 0.172" in text
    assert "times 1.2 ODE: left share 0.906" in text and "L1 0.901" in text
    assert "plus 0.5  ODE: left share 0.033 (truth 0.700), mean +1.853 (truth -0.250), L1 1.580" in text


@pytest.mark.reference
def test_problem():
    text = run("steps_needed.py")
    assert "ODE,   20 steps: left share 0.699 (truth 0.700), mean -0.247 (truth -0.250), L1 0.095" in text
    assert "SDE,   20 steps: left share 0.696 (truth 0.700), mean -0.242 (truth -0.250), L1 0.145" in text
    assert "SDE,   50 steps: left share 0.695 (truth 0.700), mean -0.238 (truth -0.250), L1 0.046" in text
    assert "ODE,   50 steps: left share 0.700 (truth 0.700), mean -0.248 (truth -0.250), L1 0.047" in text
    assert "ODE,   10 steps: left share 0.695 (truth 0.700), mean -0.246 (truth -0.250), L1 0.187" in text
