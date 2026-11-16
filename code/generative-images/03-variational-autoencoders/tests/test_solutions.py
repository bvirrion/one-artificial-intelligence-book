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


def kl(mean, logvar):
    return 0.5 * (mean**2 + math.exp(logvar) - 1 - logvar)


def test_exercise_1_closed_form_kl():
    assert f"{kl(-2, -1):.4f}" == "2.1839" and f"{kl(0.5, -4):.4f}" == "1.6342"
    # mean 0: the minimum is at variance 1, and the KL grows like half the log precision
    values = {v: 0.5 * (v - 1 - math.log(v)) for v in (0.5, 1.0, 2.0)}
    assert values[1.0] == 0 and min(values, key=values.get) == 1.0
    small = [0.5 * (v - 1 - math.log(v)) for v in (1e-2, 1e-2 / math.e)]
    assert abs(small[1] - small[0] - 0.5) < 0.01


def test_exercise_2_zero_logits():
    for x in (0.0, 0.3, 1.0):
        assert abs(-x * math.log(0.5) - (1 - x) * math.log(0.5) - math.log(2)) < 1e-12
    assert f"{784 * math.log(2):.2f}" == "543.43" and 543.05 < 784 * math.log(2)


def test_exercise_3_bits_per_pixel():
    assert f"{244.5 / (784 * math.log(2)):.3f}" == "0.450"


def test_exercise_4_gap_split():
    assert f"{-236.04 + 237.96:.2f}" == "1.92" and f"{1.92 - 1.40:.2f}" == "0.52"


def test_exercise_7_baseline_factor():
    assert 6e5 < 4.71e6 / 6.65 < 8e5 and round(71.8) == 72


def test_exercise_8_rankings():
    rows = {0.1: (-259.3, -253.7), 0.5: (-244.2, -241.9), 1.0: (-244.1, -242.3),
            2.0: (-247.8, -244.8), 4.0: (-253.3, -247.8)}
    by_elbo = sorted(rows, key=lambda b: -rows[b][0])
    by_iw = sorted(rows, key=lambda b: -rows[b][1])
    assert by_elbo == [1.0, 0.5, 2.0, 4.0, 0.1] and by_iw == [0.5, 1.0, 2.0, 4.0, 0.1]
    gaps = {b: round(iw - e, 1) for b, (e, iw) in rows.items()}
    assert min(gaps, key=gaps.get) == 1.0 and gaps[0.5] == 2.3 and gaps[0.1] == 5.6


@pytest.mark.reference
def test_exercise_4_script():
    text = run("gap_steps.py")
    for line in ("  100 steps: amortisation gap 1.39 nats", "  300 steps: amortisation gap 1.40 nats",
                 " 1000 steps: amortisation gap 1.38 nats"):
        assert line in text


@pytest.mark.reference
def test_exercise_5_script():
    text = run("ae_prior.py")
    assert "N(0, I)         : median distance to the nearest training image 4.47" in text
    assert "fitted Gaussian : median distance to the nearest training image 4.28" in text


@pytest.mark.reference
def test_exercise_6_script():
    text = run("thresholds.py")
    for counts in (" 0.1      16     16    16", " 0.5      16      8     8", " 1.0      15      7     6",
                   " 2.0       7      5     5", " 4.0       6      4     4"):
        assert counts in text
    assert "0.890 0.869 0.005" in text and "0.908 0.014 0.005" in text and "0.714 0.001" in text


@pytest.mark.reference
def test_exercise_7_script():
    text = run("score_baseline.py")
    assert "summed variance 4.71e+06, ratio to reparameterised 5.08e+07" in text
    assert "summed variance 6.65, ratio to reparameterised 71.8" in text


@pytest.mark.reference
def test_exercise_8_script():
    text = run("ranking.py")
    for row in (" 0.1  -259.3    -253.7   5.6", " 0.5  -244.2    -241.9   2.3",
                " 1.0  -244.1    -242.3   1.9", " 2.0  -247.8    -244.8   3.0",
                " 4.0  -253.3    -247.8   5.5"):
        assert row in text


BETA = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
REC = (221.0, 224.5, 227.8, 232.7, 239.9, 247.5, 259.5, 276.8, 303.9)
KL = (38.5, 23.3, 16.6, 11.8, 8.2, 5.9, 4.1, 2.7, 1.6)
ACTIVE = (16, 11, 8, 7, 5, 4, 4, 3, 2)


def test_problem_share_and_power_law():
    assert f"{11.8 / math.log(2):.1f}" == "17.0"
    ratios = [f"{KL[i] / KL[i + 1]:.2f}" for i in range(1, 8)]
    assert ratios == ["1.40", "1.41", "1.44", "1.39", "1.44", "1.52", "1.69"]
    fit = [f"{11.8 * b ** -0.5:.1f}" for b in BETA]
    assert fit == ["37.3", "23.6", "16.7", "11.8", "8.3", "5.9", "4.2", "3.0", "2.1"]
    assert all(abs(float(f) - k) < 1.25 for f, k in zip(fit[:7], KL[:7], strict=True))


def test_problem_trade_ratios_bracket_beta():
    ratios = [(REC[i + 1] - REC[i]) / (KL[i] - KL[i + 1]) for i in range(8)]
    assert [f"{r:.2f}" for r in ratios] == ["0.23", "0.49", "1.02", "2.00", "3.30", "6.67",
                                            "12.36", "24.64"]
    for i, r in enumerate(ratios):
        assert BETA[i] <= r <= BETA[i + 1] + 0.03


def test_problem_totals_and_per_unit():
    assert [f"{REC[i] + KL[i] - 221.0:.1f}" for i in range(4)] == ["38.5", "26.8", "23.4", "23.5"]
    per = [f"{k / a:.2f}" for k, a in zip(KL, ACTIVE, strict=True)]
    assert per == ["2.41", "2.12", "2.08", "1.69", "1.64", "1.48", "1.02", "0.90", "0.80"]
    assert f"{-259.5 + 4.39:.1f}" == "-255.1" and f"{-244.5 + 1.68:.1f}" == "-242.8"


@pytest.mark.reference
def test_problem_script():
    text = run("bits.py")
    for row in ("   1.0           232.7   11.8     0.048       7  -244.5         1.68",
                "   0.1           221.0   38.5     0.148      16  -259.5         4.39",
                "  32.0           303.9    1.6     0.005       2  -305.4        26.94"):
        assert row in text
    for b, r, k, a in zip(BETA, REC, KL, ACTIVE, strict=True):
        assert f"{b:6}  {r:14.1f}  {k:5.1f}" in text and f"  {a:6d}  " in text
