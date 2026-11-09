"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/16-evaluating-during-training.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout


def test_noise_and_budget_arithmetic():
    assert math.ceil(2 * (0.378 / 0.005) ** 2) == 11_431 and round(0.0064 * 64**0.5, 3) == 0.051
    assert math.ceil((0.051 / 0.005) ** 2) == 105
    assert int(0.05 / 0.95 * 28.9 * 100 / 0.94) == 161 and int(0.05 / 0.95 * 28.9 * 25 / 0.94) == 40
    assert round(0.378 / math.sqrt(160), 3) == 0.030 and round(0.378 / math.sqrt(40), 3) == 0.060
    assert round(0.095 * math.sqrt(2), 3) == 0.134 and round(0.03 / 0.134, 1) == 0.2
    for text in ("= 11\\,431$", "= 0.051$", "= 105$", "$w \\leq 161$", "$w \\leq 40$", "= 0.134$"):
        assert text in SOL, text


def test_exercise_arithmetic():
    assert round(1 - 2_223_487 / 3_710_719, 2) == 0.40 and round(0.458 / 0.182, 1) == 2.5
    assert round(1 / 0.6, 1) == 1.7 and round(0.0055 / 0.0005) == 11 and round(0.0005 * math.sqrt(2), 4) == 0.0007
    assert round(1.159 * 0.1530, 3) == 0.177 and round(1.159 * 0.0765, 3) == 0.089 and round(1.159 * 0.0382, 3) == 0.044
    assert round(0.1774 / 0.0422) == 4 and round(0.0443 / 0.0048) == 9
    assert round(4.5851 - 4.5523, 3) == 0.033 and round(4.5960 - 4.5523, 3) == 0.044
    assert round(4.5543 - 4.5523, 3) == 0.002 and round(1 - 767 / 2000, 2) == 0.62 and 968 - 767 > 200 - 10
    assert round(4.5673 - 4.5523, 3) == 0.015


def test_eval_budget_arithmetic():
    assert 2 * (0.4 / 0.005) ** 2 == 12_800 and round(12_800 * 0.003, 1) == 38.4 and int(6_000 / 38.4) == 156
    assert round(100_000 / 156, -1) == 640 and round((0.05 / 0.005) ** 2) == 100 and round(100 * 0.003, 1) == 0.3
    assert round(6_000 / 0.3) == 20_000 and round(100_000 / 20_000) == 5 and round(0.01 / 0.02 * 1_000) == 500
    assert 100_000 / 500 == 200 and round(200 * 0.3) == 60 and round(60 / 120_000 * 100, 2) == 0.05
    assert round(5_940 / 200, 1) == 29.7 and round(29.7 / 0.003, -2) == 9_900
    assert round(0.4 / math.sqrt(9_900), 3) == 0.004 and round(0.05 / math.sqrt(9_900), 4) == 0.0005
    assert round(4_000 / 200 / 0.003) == 6_667 and round(2_000 / 200 / 0.003) == 3_333
    assert round(0.4 / math.sqrt(6_667), 4) == 0.0049 and round(0.4 / math.sqrt(3_333), 4) == 0.0069
    assert round(0.05 / math.sqrt(6_667), 4) == 0.0006 and round(0.05 / math.sqrt(3_333), 4) == 0.0009
    assert round(100 * 0.003 / (0.05 * 1.2)) == 5 and round(0.01 / 2e-5) == 500
    assert round(2 * 0.4**2 / 0.05**2) == 128


@pytest.mark.reference
def test_exercise_runs():
    expected = {
        "close_ranks.py": ("all 20 checkpoints: spread of the true losses 1.135, rank correlation +1.00",
                           "the last 5: spread of the true losses 0.083, rank correlation +1.00",
                           "mean rank correlation +0.95, perfect in 64%"),
        "other_domain.py": ("training tokens: all domains 3,710,719, no quant 2,223,487",
                            "math                             2.948         2.859   -0.089",
                            "chemistry                        3.175         3.059   -0.116",
                            "quant                            2.971         3.429    0.458"),
        "cadence_noise.py": ("3.7958 3.7950 3.7961 3.7960; spread 0.0011, sd 0.0005",
                             "3.7959 3.8087 3.8005 3.7987; spread 0.0128, sd 0.0055"),
        "optimism_theory.py": ("k = 2 0.561, k = 5 1.159, k = 20 1.869",
                               "16 windows: spread of one checkpoint's estimate 0.1530; if the five were equal, optimism 0.1774",
                               "256 windows: spread of one checkpoint's estimate 0.0382; if the five were equal, optimism 0.0443"),
        "patience.py": ("     16         1                                  4.5851                         390",
                        "    256         3                                  4.5543                         767",
                        "    256         5                                  4.5543                         968"),
    }
    for script, rows in expected.items():
        out = run(script)
        for row in rows:
            assert row in out, (script, row)
