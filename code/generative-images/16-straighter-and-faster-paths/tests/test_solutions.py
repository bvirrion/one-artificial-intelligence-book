"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
FM, PAIRS = 3000 * 512, 10000 * 100


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_arithmetic():
    totals = [FM, 2 * FM + PAIRS, 3 * FM + 2 * PAIRS, FM, 4 * FM, 2 * FM]
    assert [round(c / 1e6, 2) for c in totals] == [1.54, 4.07, 6.61, 1.54, 6.14, 3.07]
    full = [3 * FM, 6 * FM + PAIRS, 9 * FM + 2 * PAIRS, 3 * FM, 3 * FM + 5 * FM, 4 * FM]
    assert [round(c / 1e6, 2) for c in full] == [4.61, 10.22, 15.82, 4.61, 12.29, 6.14]
    order = sorted(range(6), key=lambda i: totals[i])
    assert order == sorted(range(6), key=lambda i: full[i])
    assert round(0.74 / 0.0916, 1) == 8.1 and round(6.081 / 0.969, 1) == 6.3
    assert round((FM + PAIRS) / 7 / 1e6, 2) == 0.36 and round(2 * (FM + PAIRS) / 5 / 1e6, 2) == 1.01
    assert round(3 * FM / 15 / 1e6, 2) == 0.31 and round(3 * FM / 8 / 1e6, 2) == 0.58
    assert round(FM / 2 / 1e6, 2) == 0.77
    assert round((FM + PAIRS) / 7) == 362286 and round((PAIRS + 3 * FM) / 7, -3) == 801000
    assert round(0.7408 / 0.0002) == 3704 and round(1.8931 / 0.0025) == 757


@pytest.mark.reference
def test_couplings_and_jumps():
    text = run("transport_cost.py")
    for line in ("independent : 6.081", "flow        : 0.969", "reflow 1    : 0.969",
                 "reflow 2    : 0.967", "minibatch OT: 0.949"):
        assert line in text
    text = run("renoise.py")
    for line in ("distilled, 2 steps, t 0.25: SW 0.155, 8 modes, on a cluster 0.952",
                 "distilled, 2 steps, t 0.75: SW 0.148, 8 modes, on a cluster 0.903",
                 "trained  , 2 steps, t 0.25: SW 0.130, 8 modes, on a cluster 0.657",
                 "trained  , 2 steps, t 0.75: SW 0.217, 8 modes, on a cluster 0.334"):
        assert line in text


@pytest.mark.reference
def test_trained_variants():
    text = run("few_pairs.py")
    assert " 1,000 pairs: straightness 0.0004, one step SW 0.137, 8 modes, on a cluster 0.837" in text
    text = run("ot_batch.py")
    for line in ("groups of   8: straightness 0.0916, one step SW 0.444, 0 modes, on a cluster 0.039",
                 "groups of  64: straightness 0.0157, one step SW 0.196, 8 modes, on a cluster 0.386"):
        assert line in text
    text = run("ct_longer.py")
    assert "12,000 steps, 1 step(s): SW 0.249, 8 modes, on a cluster 0.291" in text
    assert "12,000 steps, 2 step(s): SW 0.154, 8 modes, on a cluster 0.519" in text


@pytest.mark.reference
def test_worth():
    text = run("worth.py")
    assert "3: 0.483, 4: 0.707, 5: 0.780, 6: 0.828, 8: 0.885, 16: 0.920" in text
    for part in ("reflow 1    : straightness 0.0002, one-step share 0.855, flow needs 8",
                 "per call saved 0.36 M", "per call saved 1.01 M", "per call saved 0.31 M",
                 "training    : straightness nan, one-step share 0.285, flow needs 3"):
        assert part in text
