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


def floor(c, t):
    return c * c / ((1 - t) ** 2 * c * c + t * t)


def test_arithmetic():
    assert 0.5 * 0.3 + 0.5 == 0.65
    for c in (0.1, 0.5, 1.0):  # the closed form of the mean floor
        assert math.isclose(c * (math.atan(c) + math.atan(1 / c)), math.pi * c / 2)
        n = 100000
        mid = sum(floor(c, (i + 0.5) / n) for i in range(n)) / n
        assert math.isclose(mid, math.pi * c / 2, rel_tol=1e-6)
    assert round(floor(0.1, 0.1), 2) == 0.55 and round(floor(0.1, 0.9), 3) == 0.012
    assert round(1.8053 - 1.7865, 4) == 0.0188 and round(1.7865 / 1.8053, 2) == 0.99
    gaps, errors = (0.1432, 0.0288, 0.0141, 0.0188, 0.0233), (0.1428, 0.0293, 0.0140, 0.0188, 0.0233)
    assert max(abs(a - b) for a, b in zip(gaps, errors, strict=True)) <= 0.0005 + 1e-12
    assert round(0.991 - 0.945, 3) == 0.046 and round(0.992 - 0.990, 3) == 0.002
    assert round(0.991 - 0.733, 3) == 0.258 and round(0.992 - 0.788, 2) == 0.20
    assert round(0.788 - 0.733, 3) == 0.055 and round(0.990 - 0.945, 3) == 0.045
    assert round(0.1103 / 0.0199, 1) == 5.5
    assert round(180.2 / 7.5) == 24


@pytest.mark.reference
def test_floor_and_paths():
    text = run("gaussian_floor.py")
    for line in ("c 0.1, uniform t: Monte Carlo 0.1559, pi c / 2 = 0.1571",
                 "c 0.5, uniform t: Monte Carlo 0.7864, pi c / 2 = 0.7854",
                 "c 1.0, uniform t: Monte Carlo 1.5757, pi c / 2 = 1.5708",
                 "c 1.0, t 0.5: Monte Carlo 2.0040, formula 2.0000",
                 "c 0.1, t 0.1: Monte Carlo 0.5519, formula 0.5525"):
        assert line in text
    text = run("few_steps.py")
    for line in ("linear path, 1 Euler calls: SW 1.347, 0 modes",
                 "linear path, 4 Euler calls: SW 0.146, 8 modes, on a cluster 0.733",
                 "linear path, 8 Euler calls: SW 0.155, 8 modes, on a cluster 0.900",
                 "vp     path, 1 Euler calls: SW 0.565, 0 modes",
                 "vp     path, 4 Euler calls: SW 0.221, 0 modes, on a cluster 0.168",
                 "vp     path, 8 Euler calls: SW 0.134, 8 modes, on a cluster 0.669"):
        assert line in text


@pytest.mark.reference
def test_solvers():
    text = run("heun_euler.py")
    for line in (" 4 calls: Euler error 0.1476", "Heun  error 0.3719, SW 0.206, 2 modes, on a cluster 0.229",
                 " 8 calls: Euler error 0.0671", "Heun  error 0.0851",
                 "16 calls: Euler error 0.0375, SW 0.163, 8 modes, on a cluster 0.940",
                 "Heun  error 0.0230, SW 0.160, 8 modes, on a cluster 0.936",
                 "40 calls: Euler error 0.0162, SW 0.169, 8 modes, on a cluster 0.954",
                 "Heun  error 0.0091, SW 0.171, 8 modes, on a cluster 0.953"):
        assert line in text
    text = run("exact_field.py")
    for line in ("  4 Euler calls: SW 0.102, 8 modes, on a cluster 0.788",
                 " 10 Euler calls: SW 0.090, 8 modes, on a cluster 0.982",
                 " 20 Euler calls: SW 0.088, 8 modes, on a cluster 0.990",
                 "100 Euler calls: SW 0.087, 8 modes, on a cluster 0.992"):
        assert line in text


@pytest.mark.reference
def test_problem():
    text = run("gap.py")
    for line in ("floor 1.7865",
                 "width 128,  250 steps: loss 1.9297, gap 0.1432, field error 0.1428; 100 calls: SW 0.174,"
                 " 8 modes, on a cluster 0.370",
                 "width 128, 1000 steps: loss 1.8153, gap 0.0288, field error 0.0293; 100 calls: SW 0.133,"
                 " 8 modes, on a cluster 0.902",
                 "width  32, 4000 steps: loss 1.8006, gap 0.0141, field error 0.0140; 100 calls: SW 0.112,"
                 " 8 modes, on a cluster 0.931",
                 "width 128, 4000 steps: loss 1.8053, gap 0.0188, field error 0.0188; 100 calls: SW 0.167",
                 "width 512, 4000 steps: loss 1.8098, gap 0.0233, field error 0.0233; 100 calls: SW 0.165,"
                 " 8 modes, on a cluster 0.961"):
        assert line in text
