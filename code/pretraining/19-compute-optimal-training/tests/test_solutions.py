"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.runcache import PINNED

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/19-compute-optimal-training.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    r = 0.1578 / 0.1802
    P = (r * 8.203e7**r * 9.523e11 / (6 * 7.753e8)) ** (1 / (r + 1))
    assert round(r, 4) == 0.8757 and round(P) == 78_736 and round(1 / (r + 1), 3) == 0.533
    assert round(math.log(165_703 / 78_033) / math.log(4), 3) == 0.543
    assert round(math.log(4_341_413 / 2_453_755) / math.log(4), 3) == 0.412
    assert round(28.3 * 81_643) == 2_310_497
    assert round(math.log(165_703 / 81_643) / math.log(4), 3) == 0.511
    assert round(math.log(4_341_413 / 2_310_497) / math.log(4), 3) == 0.455
    assert round(math.log(1.05) / math.log(4), 3) == 0.035
    assert round(204_384 / 48_480, 1) == 4.2 and round(908_160 / 171_264, 1) == 5.3
    assert round(428_592 / 84_000, 2) == 5.10 and round(6 / (428_592 / 84_000), 3) == 1.176
    per = 9.523e11 / 2_453_755
    assert round(per / 1e5, 3) == 3.881 and round(per / 78_033, 2) == 4.97 and round(6 / (per / 78_033), 3) == 1.206
    assert round(2_018_529 * 78_628 / 78_033) == 2_033_920 and round(2_453_755 / 2_033_920, 3) == 1.206
    values = (31.4, 28.1, 24.7)
    mean = sum(values) / 3
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / 2)
    assert round(mean, 2) == 28.07 and round(sd, 2) == 3.35 and round(sd**2, 1) == 11.2
    assert round((47.1 + 42.7 + 37.1 + 47.4 + 39.7 + 39.1) / 2 / 60, 1) == 2.1 and round(9 * 126.5 / 60) == 19
    assert round(3.326 - 3.233, 2) == 0.09
    assert round(3.7985 - 3.233, 2) == 0.57 and round(1 - 0.975, 3) == 0.025 and round(1 - 0.714, 2) == 0.29
    assert round(4.0125 - 3.233, 2) == 0.78
    for text in ("0.533", "1.206", "3.35", "0.789, 0.472, 0.290 and 0.213", "1.148 times", "1.259 times"):
        assert text in SOL, text


@pytest.mark.reference
def test_exercise_runs():
    expected = {
        "refit.py": ("17 runs past 262,144 tokens", "kaplan    rmse 0.0460", "P    80,361 (+3% from the measured 78,033)",
                     "P   151,280 (-9% from the measured 165,703)", "hoffmann  rmse 0.0661: E 2.422",
                     "P    82,252 (+5% from the measured 78,033)", "P   125,919 (-24% from the measured 165,703)"),
        "parabola.py": ("optimum near P 78,033, loss 3.233, rms 0.0000", "optimum near P 82,170, loss 3.264, rms 0.0181",
                        "optimum near P 82,192, loss 3.326, rms 0.0640"),
        "warmup.py": ("warmup 100 3.7985  warmup 50 3.8175  warmup 20 4.3843",
                      "warmup 100 4.0125  warmup 50 4.4786  warmup 20 4.7018"),
        "serving.py": ("P 0.789 P0, 30 tokens", "P 0.472 P0, 109 tokens", "P 0.290 P0, 625 tokens",
                       "P 0.213 P0, 3,733 tokens", "0.975 of the compute", "0.714 of the compute",
                       "0.388 of the compute", "0.249 of the compute", "reaches the loss: 0.1464 P0"),
        "decision.py": ("P 9.045e+09 on D 1.843e+11, 20.4 tokens a parameter, loss 2.1411",
                        "3802 draws: P from 1.968e+09 to 6.445e+10", "0.4 to 430.4 tokens",
                        "loss 2.1511 (+0.0100); to reach 2.1411 it needs 1.057e+11 tokens, 1.148 times",
                        "loss 2.1510 (+0.0099); to reach 2.1411 it needs 4.641e+11 tokens, 1.259 times"),
    }
    for script, rows in expected.items():
        out = run(script)
        for row in rows:
            assert row in out, (script, row)
