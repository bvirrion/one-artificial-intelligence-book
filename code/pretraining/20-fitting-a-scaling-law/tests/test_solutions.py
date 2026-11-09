"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from lab.runcache import PINNED
from scipy.stats import chi2

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/20-fitting-a-scaling-law.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True, env={**os.environ, **PINNED}).stdout


def test_exercise_arithmetic():
    lo, hi = chi2.ppf([0.05, 0.95], 2)
    assert round(lo, 4) == 0.1026 and round(hi, 3) == 5.991
    assert round(math.sqrt(2 / hi), 3) == 0.578 and round(math.sqrt(2 / lo), 3) == 4.415
    assert round(0.0084 * math.sqrt(2 / hi), 4) == 0.0049 and round(0.0084 * math.sqrt(2 / lo), 4) == 0.0371
    assert round(math.sqrt(2 / lo) / math.sqrt(2 / hi), 1) == 7.6
    f = (0.0084 / 0.0014) ** 2
    assert round(f) == 36 and round(1 / (1 + f), 3) == 0.027 and round(2 / (1 + f), 3) == 0.054
    kaplan = (0.0528, -0.0603, -0.0253, -0.0222, 0.0337, 0.0410, -0.1242, -0.0075, 0.0218, -0.0034, 0.0308, 0.2111,
              0.0011, 0.0538, -0.0187, -0.0865, 0.0318)
    floor = (0.1046, 0.1411, -0.0283, -0.0365, -0.2039, 0.0572, -0.1190, 0.0017, 0.0207, -0.0190, 0.0812, 0.6765,
             -0.0443, 0.0357, 0.1339, -0.1746, -0.0292)
    left = sum(e * e for e in floor)
    assert round(left, 3) == 0.610 and round(0.6765**2, 3) == 0.458 and round(0.6765**2 / left, 3) == 0.751
    assert round(math.sqrt((left - 0.6765**2) / 16), 4) == 0.0974
    ss = sum(e * e for e in kaplan)
    assert round(0.2111**2 / ss, 2) == 0.53 and round(math.sqrt((ss - 0.2111**2) / 16), 3) == 0.049
    assert sum(abs(k) < abs(h) for k, h in zip(kaplan, floor, strict=True)) == 12
    assert round(0.2111 / 0.6765, 2) == 0.31
    assert round(1 / 0.0478) == 21 and round(2.872 - 2.788, 2) == 0.08
    assert round((3.120 - 2.941) / 3.29, 3) == 0.054 and round((3.047 - 2.9451) / 0.054, 1) == 1.9
    assert round((17 / 18) ** 18, 3) == 0.357
    assert round(2.970 - 2.652, 2) == 0.32 and round(2.798 - 2.564, 2) == 0.23
    assert round(3.011 - 2.604, 2) == 0.41 and round(2.949 - 2.596, 2) == 0.35
    assert round(2.808 - 2.675, 2) == 0.13 and round(2.901 - 2.785, 2) == 0.12
    assert round(0.0271 - 0.0256, 4) == 0.0015 and round(8.03e12 + 5.36e12, 14) == 1.339e13
    for text in ("0.578\\,s", "4.415\\,s", "0.751", "0.357", "0.0974"):
        assert text in SOL, text


@pytest.mark.reference
def test_exercise_runs():
    expected = {
        "loo_kaplan.py": ("372,736  kaplan +0.2111  floor +0.6765", "1,048,576  kaplan -0.1242  floor -0.1190",
                          "681,984  kaplan -0.0865  floor -0.1746"),
        "weights.py": ("median seed sd 0.0084; weights from 21 to 735",
                       "unweighted  E 2.422, a 1.109, b 0.492; rms of residual/sd 14.0; target 2.872",
                       "weighted    E 2.099, a 1.105, b 0.403; rms of residual/sd 8.0; target 2.788"),
        "drop_small.py": ("without D < P  15 runs, rmse 0.0452; 90 %: E 2.365-2.750, a 0.631-1.246, b 0.600-1.333; "
                          "target 2.820 (2.750-2.904)",),
        "designs.py": ("8 runs, hoffmann  rmse 0.0546; target 2.808 (2.652-2.970)",
                       "8 runs, kaplan    rmse 0.0322; target 2.675 (2.564-2.798)",
                       "11 runs, hoffmann  rmse 0.0630; target 2.901 (2.604-3.011)",
                       "11 runs, kaplan    rmse 0.0377; target 2.785 (2.596-2.949)"),
        "decision.py": ("target sd now 0.0526", "G5 on 3,145,728: 1.76e+13 FLOPs, sd left 0.0236",
                        "G4 on 3,145,728: 8.03e+12 FLOPs, sd left 0.0271",
                        "G4 on 2,097,152: 5.36e+12 FLOPs, sd left 0.0368",
                        "G3 on 3,145,728: 2.86e+12 FLOPs, sd left 0.0433",
                        "G3 on 2,097,152: 1.90e+12 FLOPs, sd left 0.0490",
                        "pair G2 on 2,097,152 + G4 on 3,145,728: 9.23e+12 FLOPs, sd left 0.0256",
                        "pair G1 on 2,097,152 + G4 on 3,145,728: 8.46e+12 FLOPs, sd left 0.0256",
                        "pair G1 on 3,145,728 + G4 on 3,145,728: 8.68e+12 FLOPs, sd left 0.0263",
                        "G1 on 2,097,152 + G3 on 3,145,728, 3.29e+12 FLOPs, sd left 0.0420"),
    }
    for script, rows in expected.items():
        out = run(script)
        for row in rows:
            assert row in out, (script, row)
