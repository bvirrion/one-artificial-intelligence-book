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
    betas = [1e-4 + (0.02 - 1e-4) * i / 99 for i in range(100)]
    assert round(sum(betas), 3) == 1.005 and round(math.exp(-1.005), 3) == 0.366
    assert round(math.prod(1 - b for b in betas), 3) == 0.364
    assert round(sum(b * b for b in betas) / 2, 3) == 0.007
    assert round(math.exp(-10.05) * 1e5, 1) == 4.3
    assert round(-0.5 * math.log(1 - 0.364), 3) == 0.226
    assert round(0.5 * (-0.364 - math.log(1 - 0.364)), 3) == 0.044
    assert round(0.02 * 1000 / 20, 9) == 1
    assert round(0.348 * 2.04e-5 / (1 - 2.04e-5) * 1e6, 1) == 7.1
    assert round(0.4598 - 0.2832, 3) == 0.177 and round(0.3185 - 0.2832, 3) == 0.035
    assert round(0.1766 / 0.1482, 2) == 1.19 and round(0.0353 / 0.0648, 2) == 0.54
    assert round(0.3448 - 0.2798, 3) == 0.065 and round(0.065 / 0.0695, 2) == 0.94
    assert round(0.102 + 0.724, 3) == 0.826


@pytest.mark.reference
def test_gaussian_drift():
    text = run("gaussian_drift.py")
    for line in ("per pixel in [-1, 1]: 0.3480", "terminal SNR 5.71e-01: drift +0.1482",
                 "terminal SNR 1.00e-02: drift +0.0648", "terminal SNR 2.04e-05: drift +0.0036",
                 "terminal SNR 1.00e-03: drift +0.0246", "terminal SNR 1.00e-04: drift +0.0080",
                 "|drift| <= 0.02: 6.51e-04", "|drift| <= 0.01: 1.58e-04"):
        assert line in text


@pytest.mark.reference
def test_cached_model_scripts():
    text = run("per_class.py")
    for word in ("sandal         0.139 ( 932)     0.452 (  10)     0.179 ( 176)",
                 "bag            0.355 ( 922)     0.463 ( 826)     0.312 ( 123)",
                 "coat           0.391 ( 814)", "0.201 (  62)"):
        assert word in text
    text = run("prior_fix.py")
    assert "N(0, I)      : mean pixel 0.4594" in text and "matched mean : mean pixel 0.2664" in text
    text = run("flow_late.py")
    for line in ("t =  1.0: SNR there 0.00e+00, mean pixel 0.2798",
                 "t = 0.99: SNR there 1.02e-04, mean pixel 0.2846",
                 "t = 0.95: SNR there 2.77e-03, mean pixel 0.3116",
                 "t =  0.9: SNR there 1.23e-02, mean pixel 0.3448"):
        assert line in text
