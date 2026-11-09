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
SOL = " ".join((ROOT / "parts/pretraining/solutions/18-scaling-laws.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    assert round(math.exp(-math.log(0.9) / 0.0504), 2) == 8.09 and round(math.exp(-math.log(0.9) / 0.1166), 2) == 2.47
    assert round(2.802 - 1.492, 3) == 1.310 and round(0.2802 / 1.310, 2) == 0.21
    assert round(2.802 / (1.987 * math.log(2)), 3) == 2.034 and round(2.034 * 4 * math.log(2), 2) == 5.64
    assert round(6 * 171_264 * 1_048_576 / 1e12, 3) == 1.077 and round(1.0775 / 0.952 - 1, 2) == 0.13
    assert round(6 * (33_792 + 4_096) * 1_048_576 / 1e11, 2) == 2.38
    assert round(3.887 - 3.860, 3) == 0.027 > 0.024 and round(4.351 - 3.874, 3) == 0.477
    assert round(3.3555 - 3.3252, 2) == 0.03 and round(3.7817 - 3.3555, 2) == 0.43
    assert round(2.9223 - 2.8023, 3) == 0.120 and round(3.0075 - 2.8023, 3) == 0.205
    assert round(3.0178 - 2.8023, 3) == 0.216 and 5 <= 0.120 / 0.024 and 0.216 / 0.024 <= 9.1
    c = 1.492 + 4677 * 171_264**-0.8415
    assert round(4677 * 171_264**-0.8415, 3) == 0.184 and round(c, 3) == 1.676
    assert round(0.232 * (2.911 - c) / 2.911, 3) == 0.098 and round(2 * c, 2) == 3.35
    c1 = 1.492 + 4677 * 48_480**-0.8415
    assert round(0.232 * (3.380 - c1) / 3.380, 3) == 0.093
    sigma = 0.024 / 3.4
    sxx = 2 * math.log(4) ** 2
    assert round(sigma, 4) == 0.0071 and round(sxx, 2) == 3.84 and round(sigma / math.sqrt(sxx), 4) == 0.0036
    x0 = math.log(1e12) - math.log(2**20)
    assert round(x0, 2) == 13.77 and round(math.sqrt(1 / 3 + x0**2 / sxx), 2) == 7.05
    assert round(sigma * math.sqrt(1 / 3 + x0**2 / sxx), 3) == 0.050 and round((1.564 - 0.551) / 0.04) == 25
    assert round(3.8378 - 3.8867, 3) == -0.049 and round(3.8975 - 3.8720, 3) == 0.026
    assert round(2.026 - 1.849, 3) == 0.177 and round(2.026 - 1.785, 3) == 0.241 and round(0.177 / 0.241, 2) == 0.73
    assert round(2.016 - 1.849, 2) == 0.17
    for text in ("8.09 times", "2.47 times", "= 5.64$ nats", "= 1.077 \\times 10^{12}$", "0.098", "0.0036", "= 0.050$",
                 "= 0.177$ nats, 73\\,\\%"):
        assert text in SOL, text


@pytest.mark.reference
def test_exercise_runs():
    expected = {
        "recipe.py": ("peak 0.004 4.0220, peak 0.008 3.8867, peak 0.016 3.8603",
                      "peak 0.002 3.8980, peak 0.004 3.8739, peak 0.008 4.3505",
                      "warmup 51 3.7817, warmup 100 3.3555, warmup 205 3.3252"),
        "holdout.py": ("measured 2.8023", "predicts 2.9223, error +0.1200", "predicts 3.0075, error +0.2052",
                       "predicts 3.0178, error +0.2155"),
        "transient.py": ("G1: 256 updates of 16 windows 3.8867, 1024 of 4 3.8378",
                         "G3: 256 updates of 16 windows 3.8700, 1024 of 4 3.8789",
                         "G4: 256 updates of 16 windows 3.8720, 1024 of 4 3.8975"),
        "memo.py": ("predicts 1.849", "E 1.785, a 0.2834, b 0.3051, A 22.34, B 176.4; predicts 2.026",
                    "the true law gives 2.016", "rmse 0.0194", "rmse 0.0069"),
    }
    for script, rows in expected.items():
        out = run(script)
        for row in rows:
            assert row in out, (script, row)
