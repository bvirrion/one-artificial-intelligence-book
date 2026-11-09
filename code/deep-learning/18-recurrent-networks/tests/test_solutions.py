"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "18-recurrent-networks"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def sigmoid(b):
    return 1 / (1 + math.exp(-b))


def test_exercise_1_counts():
    text = run("counts.py")
    for i, h in ((16, 64), (32, 128), (512, 1024)):
        for name, sets in (("RNN ", 1), ("GRU ", 3), ("LSTM", 4)):
            n = sets * (h * (i + h) + 2 * h)
            assert f"hidden {h:4d}, {name}: formula {n:8d}, PyTorch {n:8d}" in text
    assert "5\\,248, 15\\,744 and 20\\,992" in SOL and "1\\,574\\,912, 4\\,724\\,736 and 6\\,299\\,648" in SOL


def test_exercise_2_embedding_arithmetic():
    assert 50_000 * 512 == 25_600_000 and round(25_600_000 * 4 / 1e6) == 102
    assert "= 25.6$ million multiply-adds" in SOL and "102 MB in float32" in SOL


def test_exercise_3_radius():
    text = run("radius_default.py")
    rows = {int(m[1]): [float(v) for v in m[2].split()]
            for m in re.finditer(r"hidden +(\d+): spectral radius over five seeds ([\d. ]+)", text)}
    assert (min(rows[6]), max(rows[6])) == (0.49, 0.67) and (min(rows[64]), max(rows[64])) == (0.56, 0.63)
    assert (min(rows[256]), max(rows[256])) == (0.58, 0.60)
    assert round(1 / math.sqrt(3), 3) == 0.577 and f"{0.58**20:.0e}" == "2e-05"
    assert "0.49 to 0.67 at width 6, 0.56 to 0.63 at 64 and 0.58 to 0.60 at 256" in SOL


@pytest.mark.reference
def test_exercise_4_denormals():
    text = run("denormals.py")
    ms = {(m[1], int(m[2])): float(m[3])
          for m in re.finditer(r"flush denormals (\w+) *, lag (\d+): +(\d+) ms", text)}
    assert ms[("False", 200)] > 4 * ms[("True", 200)]
    assert ms[("False", 100)] < 2 * ms[("True", 100)]
    assert 0.5**100 > 2**-126 > 0.5**200 and f"{2**-126:.1e}" == "1.2e-38"
    assert round(594 / 59) == 10 and "594 ms with them and 59 ms without, ten times less" in SOL


@pytest.mark.reference
def test_exercise_5_clip_sweep():
    text = run("clip_sweep.py")
    blocks = dict(re.findall(r"threshold (\S+):\n(.*?)(?=threshold |\Z)", text, re.S))
    for threshold, final, median, largest in (("None", "15.385", "3.58", "3.9e+06"), ("0.25", "1.722", "0.46", "3.0e+00"),
                                              ("1.0", "1.782", "0.43", "8.5e+00"), ("5.0", "2.812", "0.91", "4.8e+01"),
                                              ("25.0", "4.975", "1.75", "2.6e+04")):
        assert f"step  1500  loss {final}" in blocks[threshold]
        assert f"median gradient norm {median}, largest {largest}" in blocks[threshold]
    assert "to 1.722 and 1.782; 5 only partly, to 2.812, after a largest gradient of 48" in SOL
    assert "at 4.975, with a largest gradient of $2.6\\times10^{4}$" in SOL and 3 * 0.25 == 0.75


@pytest.mark.reference
def test_exercise_6_stale_state():
    text = run("stale_state.py")
    assert "state reset  : test loss 1.629, on the first 8 characters 1.871" in text
    assert "state carried: test loss 1.652, on the first 8 characters 2.038" in text
    assert "is 1.629, and 1.871 on the first 8" in SOL and "it is 1.652, and 2.038 on the first 8" in SOL


def test_exercise_7_gate_product():
    text = run("gate_product.py")
    for b, ratio in ((0.0, "1.1e-20"), (1.0, "8.3e-08"), (2.0, "5.1e-02"), (4.0, "3.6e+00")):
        power = f"{sigmoid(b) ** 100:.1e}"
        assert f"forget bias {b}: |grad| at the first symbol / at GO = {ratio}; sigma(b) = {sigmoid(b):.3f}, " \
               f"sigma(b)^100 = {power}" in text
    assert [f"{sigmoid(b) ** 100:.1e}" for b in (0, 1, 2, 4)] == ["7.9e-31", "2.5e-14", "3.1e-06", "1.6e-01"]
    assert f"{1.2**100:.0e}" == "8e+07" and "$1.2^{100} \\approx 8\\times10^{7}$" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_8_gru_reset_position():
    text = run("gru_by_hand.py")
    assert "reset after the product: largest gap to nn.GRU 6.0e-08" in text
    assert "reset before the product: largest gap to nn.GRU 6.7e-02" in text
    assert "to $6.0\\times10^{-8}$" in SOL and "up to $6.7\\times10^{-2}$" in SOL


def test_weekend_problem_lag_budget():
    text = run("lag_budget.py")
    assert "rho 0.5: floor 1e-03: measured lag 9, budget ln(floor)/ln(rho) = 10.0" in text
    assert "rho 0.5: floor 1e-06: measured lag 18, budget ln(floor)/ln(rho) = 19.9" in text
    assert "rho 1.0: floor 1e-03: measured lag 41" in text and "rho 1.0: floor 1e-06: measured lag 80" in text
    budgets = [round(math.log(1e-6) / math.log(r)) for r in (0.9, 0.99, 0.999)]
    assert budgets == [131, 1375, 13809]
    for rho, steps in zip((0.9, 0.99, 0.999), budgets, strict=True):
        assert f"rho {rho}: lag budget at a floor of 1e-6: {steps} steps" in text
    assert "19.9 steps for $\\rho = 0.5$, 131 for 0.9, 1\\,375 for 0.99, 13\\,809 for 0.999" in SOL
    # question 7: effective factor per step at rho = 1
    assert round(1e-3 ** (1 / 41), 3) == 0.845 and round(1e-6 ** (1 / 80), 3) == 0.841
    assert "$(10^{-3})^{1/41} = 0.845$ and $(10^{-6})^{1/80} = 0.841$" in SOL
    # question 9: the plain network's measured factor, from s04's printed norms
    factor = (5.0e-10 / 3.5) ** (1 / 29)
    assert round(factor, 3) == 0.458 and round(math.log(1e-6) / math.log(factor), 1) == 17.7
    # question 11: budgets along the cell state for each forget bias
    sig = [round(math.log(1e-6) / math.log(sigmoid(b)), 1) for b in (0, 1, 2, 4)]
    assert sig[:3] == [19.9, 44.1, 108.8] and round(sig[3]) == 761
    assert "$\\sigma(1) = 0.731$: 44.1; $\\sigma(2) = 0.881$: 108.8; $\\sigma(4) = 0.982$: 761" in SOL
    # question 16 and 17
    assert round(sigmoid(4) ** 50, 2) == 0.40
    assert "about 6 MiB of activations" in text and "about 750 MiB of activations" in text
    assert round(32 * 64 * 128 * 6 * 4 / 2**20) == 6 and round(32 * 1000 * 1024 * 6 * 4 / 2**20) == 750
