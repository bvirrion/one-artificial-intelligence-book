"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.stats import chi2

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "01-what-generative-modelling-is"
SOL = " ".join((ROOT / f"parts/generative-images/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script), *args],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_arithmetic():
    assert math.isclose((6 / 30) ** 2, 0.04)
    assert f"{30 / (2000 * 0.04):.3f}" == "0.375" and f"{math.log(0.375):.3f}" == "-0.981"
    assert "$900 - 801 = 99$" in SOL


def test_exercise_2_own_term():
    own = -math.log(2000 * 2 * math.pi * 0.003 ** 2)
    assert f"{own:.3f}" == "2.180" and f"{2.180 + math.log(9):.3f}" == "4.377"
    assert f"{math.exp(0.097) - 1:.2f}" == "0.10"


def test_exercise_3_counts():
    counts = [40, 44, 88, 84, 269, 101, 63, 29]
    assert sum(counts) == 718 and f"{718 / 2000:.3f}" == "0.359"
    assert sum(c >= 62.5 for c in counts) == 5 and sum(c >= 125 for c in counts) == 1
    assert min(counts) == 29


def test_exercise_4_mass_shares():
    assert f"{100 / 2100:.2f}" == "0.05" and f"{3600 / 5600:.2f}" == "0.64"


def test_exercise_8_bic_penalty():
    assert f"{math.log(2000):.1f}" == "7.6" and abs(6 * math.log(2000) - 45.6) < 0.1


def test_problem_blur_edges_and_copy_estimates():
    hb = {d: 0.1 * math.sqrt(chi2.ppf(0.99, d) / chi2.ppf(0.90, d) - 1) for d in (2, 4, 8, 16, 32)}
    assert [f"{hb[d]:.3f}" for d in hb] == ["0.100", "0.084", "0.071", "0.060", "0.051"]
    taus = {2: 0.0027, 4: 0.0287, 8: 0.1065, 16: 0.2503, 32: 0.4728}
    est = [taus[d] / math.sqrt(chi2.ppf(0.10, d)) for d in taus]
    assert [f"{e:.3f}" for e in est] == ["0.006", "0.028", "0.057", "0.082", "0.100"]
    assert f"{0.1 * math.sqrt(chi2.ppf(0.99, 2)):.4f}" == "0.3035"
    assert f"{chi2.cdf(9, 32):.0e}" == "2e-05"
    assert f"{8 ** -0.5:.2f}" == "0.35" and f"{8 ** (-1 / 16):.2f}" == "0.88"
    assert 140 < 0.73 ** -16 < 160 and 3000 < (0.06 / 0.1) ** -16 < 4000
    assert abs((2.326 - 1.282) * math.sqrt(2) - 1.48) < 0.01


@pytest.mark.reference
def test_exercise_2_script():
    o = run("own_term.py")
    assert "training log-likelihood 4.390, gap 0.013" in o and "gap 0.097" in o


@pytest.mark.reference
def test_exercise_4_script():
    o = run("smoothing.py")
    for line in ("  60   0.01    -0.325    -0.482", "  10   0.00    -1.539    -1.528", "  60   1.00    -1.238    -1.303"):
        assert line in o
    assert o.count("-inf") == 3


@pytest.mark.reference
def test_exercise_5_script():
    o = run("loo.py")
    assert "    0.050    -0.348" in o and "    0.003   -20.883" in o and "    1.000    -3.420" in o


@pytest.mark.reference
def test_exercise_6_script():
    o = run("copy_threshold.py")
    assert "test points       0.010  0.050  0.200    0.040-0.072" in o
    assert "bandwidth 0.003   0.065  0.372  0.900    0.302-0.483" in o


@pytest.mark.reference
def test_exercise_7_script():
    o = run("digits_copy.py")
    assert "median ratio 0.918" in o
    for line in ("     0.08      7.4      0.892", "     0.10     24.9      0.108", "0.000         0.785",
                 "     0.03   -469.3      1.000         0.230"):
        assert line in o


@pytest.mark.reference
def test_exercise_8_script():
    o = run("gmm_k.py")
    for line in (" 8   -0.286    1534.5      8    0.984", " 9   -0.286    1581.2", "10   -0.286    1628.3",
                 " 6   -0.978    4185.2      8    0.645"):
        assert line in o


@pytest.mark.reference
def test_problem_window_script():
    o = run("window.py")
    for text in ("d = 16, n = 2000: test quality 0.990, copy threshold 0.2503", "0.100   0.018    0.529    10.23",
                 "0.100   0.110    0.272    21.61", "0.070   0.046    0.902     4.47"):
        assert text in o
    o = run("window.py", "16000", "16")
    assert "copy threshold 0.2177" in o and "0.070   0.120    0.850" in o and "0.050   0.745    0.941" in o
