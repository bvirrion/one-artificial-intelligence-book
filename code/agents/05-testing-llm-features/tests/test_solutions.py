"""Every number in chapter 5's solutions: the arithmetic is recomputed, the quick exercises run as fast tests (the
stand-in, a second or less each), and the three slow scripts, ex6, ex7 and the problem, are reference tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/agents/solutions/05-testing-llm-features.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True,
                          cwd=EXERCISES, check=True).stdout


def test_arithmetic():
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)
    assert round(z ** 2, 2) == 7.85 and round(2 * (1.96 + 0.84) ** 2, 1) == 15.7
    assert round(math.sqrt(0.03 * 0.97), 3) == 0.171
    assert round((0.410 ** 2 - 0.131 ** 2) / (1 - 1 / 16), 3) == 0.161
    assert round(3304 / 2928 - 1, 2) == 0.13 and round(1 - 413 / 1464, 2) == 0.72
    assert round(30 * 0.3 * (1 - 0.178), 1) == 7.4 and round(21 * (1 - 0.119), 1) == 18.5 and "18.5 of them" in SOL
    assert math.ceil(7.85 * 0.16 / 0.04) == 32 and round(32 / 0.03, -1) == 1070
    assert round(math.sqrt(0.04 * 0.96), 1) == 0.2 and round(7.85 * 0.04 / 0.02 ** 2) == 785
    assert 0.5 ** 3 == 0.125 and "1\\,070 cases" in SOL and "about 785 cases" in SOL


def test_ex1_ex2_ex3():
    out = run("ex1_hand_cases.py")
    assert out.count("all 11 hand cases pass") == 5 and "v1: fails Order 1217" in out
    out = run("ex2_mcnemar.py")
    for line in ("v1 -> v2: discordant 4 up, 16 down; z-test p 0.0064, McNemar p 0.0118",
                 "v1 -> v3: discordant 4 up, 0 down; z-test p 0.0439, McNemar p 0.1250",
                 "v4 -> v5: discordant 0 up, 6 down; z-test p 0.0131, McNemar p 0.0312",
                 "v4 -> v6: discordant 1 up, 0 down; z-test p 0.3173, McNemar p 1.0000"):
        assert line in out
    out = run("ex3_unpaired.py")
    for paired, unpaired in (("0.086", "0.106"), ("0.039", "0.077"), ("0.047", "0.081"), ("0.020", "0.064")):
        assert f"width {paired}; unpaired" in out and f"width {unpaired}" in out
        assert f"{unpaired} against {paired}" in SOL
    assert "unpaired 0.005 [-0.027, 0.037]" in out and "unpaired 0.020 [-0.018, 0.058]" in out


def test_ex4_ex5_ex8():
    out = run("ex4_margin.py")
    assert "v4 -> v5    -0.054   reject  reject  reject  accept" in out
    assert "v4 -> v6    -0.005   reject  accept  accept  accept" in out
    out = run("ex5_graders.py")
    assert "same_text  v3 0.480  v4 0.970" in out
    assert out.count("v3 0.970  v4 0.970  v4 - v3 0.000 [0.000, 0.000]") == 2
    out = run("ex8_slices.py")
    assert "v1 -> v2 per dozen n  45  -0.356 [-0.497, -0.214]  reject  worse (Holm)" in out
    assert "v1 -> v2 dozens    n   7  0.571 [0.175, 0.967]" in out
    assert "v4 -> v5 plain     n 148  -0.041" in out and "worse (Holm)" in out.splitlines()[6]


@pytest.mark.reference
def test_ex6_ex7():
    out = run("ex6_rerun.py")
    assert "v1 -> v3: passed for 10 of 10 within 20 runs; runs needed: 5 1 5 1 6 8 5 3 2 1" in out
    assert "v1 -> v1: passed for 9 of 10" in out and "v4 -> v5: passed for 3 of 10" in out
    assert "v1 -> v2: passed for 1 of 10 within 20 runs; runs needed: - - - 17" in out
    out = run("ex7_items_or_samples.py")
    for w in ("0.0487", "0.0387", "0.0378"):
        assert f"mean width {w}" in out and w in SOL


@pytest.mark.reference
def test_problem():
    out = run("pb_cases.py")
    for s in ("sd of a case's difference 0.171", "formula 256, items_for_power 256; at 200: 0.699",
              "k = 1 0.410, k = 16 0.131", "sigma_c^2 0.0071", "sigma_s^2 0.1607",
              "k  1:  1464 cases", "k  2:   763 cases", "k  4:   413 cases", "k 16:   150 cases",
              "2928 calls", "3052 calls", "3304 calls", "4800 calls", "power at 200 cases, k 1: 0.178",
              "sd 0.363; cases for a no-change to pass 80% of runs: 2590", "accepts 0.119 at 200 cases",
              "detect gate rejects v4 -> v5 in 0.24 (formula 0.18)", "bound gate rejects v1 -> v1 in 0.87 (formula 0.88)",
              "3-point regressions: 7.4 a month"):
        assert s in out, s
