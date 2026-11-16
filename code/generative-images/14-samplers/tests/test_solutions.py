"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))

from s05_euler_heun import karras_grid  # noqa: E402


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def factors(n):
    grid = karras_grid(n)
    return [round((s - t) / (2 * t), 2) for s, t in zip(grid[:-2], grid[1:-1], strict=True)]


def test_arithmetic():
    assert [round(f, 1) for f in factors(6)] == [1.1, 1.4, 2.2, 4.1, 12.4]
    assert factors(6)[:2] == [1.05, 1.43] and round(factors(6)[2], 2) == 2.18
    assert round(factors(6)[3], 2) == 4.07
    assert [round(f, 1) for f in factors(11)] == [0.4, 0.4, 0.5, 0.5, 0.6, 0.7, 0.9, 1.1, 1.6, 2.6]
    assert [round(f, 1) for f in factors(3)] == [12.7, 287.2]
    assert [round(s, 3) for s in karras_grid(6)[1:5]] == [48.995, 12.665, 2.364, 0.259]
    c = 0.1
    assert round(0.259 / (c * c + 0.259 ** 2), 2) == 3.36 and round(1 / 0.259, 1) == 3.9
    assert round(0.01 / (c * c + 0.01 ** 2), 2) == 0.99
    assert round(0.249 / 2 * 0.99, 2) == 0.12 and round(2.105 / 2 * 3.36, 1) == 3.5
    assert round(8.0, 1) == round((karras_grid(20, rho=1.0)[0] - karras_grid(20, rho=1.0)[1]), 1)
    # problem: margins of Euler over DDIM, ring and digits, from budget.py's lines
    ring = [0.616 - 0.574, 0.356 - 0.353, 0.318 - 0.309, 0.300 - 0.293, 0.292 - 0.289,
            0.289 - 0.286]
    digits = [69.46 - 64.07, 35.98 - 33.31, 29.50 - 29.03, 26.77 - 26.00, 25.47 - 25.21,
              25.03 - 24.83]
    assert round(min(ring), 3) == 0.003 and round(max(ring), 2) == 0.04
    assert round(min(digits), 1) == 0.2 and round(max(digits), 1) == 5.4


@pytest.mark.reference
def test_heun_variants():
    text = run("heun_variants.py")
    assert "levels: 152 49 12.7 2.36 0.259 0.01 0" in text
    assert "Heun throughout:       SW 0.994, 0 modes, on a cluster 0.001" in text
    assert "Euler on step 3 only:  SW 1.118, 0 modes, on a cluster 0.003" in text
    assert "Euler on step 4 only:  SW 0.272, 8 modes, on a cluster 0.398" in text
    assert "Euler on step 5 only:  SW 0.735, 0 modes, on a cluster 0.009" in text
    assert "Euler on steps 4 and 5: SW 0.247, 8 modes, on a cluster 0.702" in text
    assert "Euler throughout:      SW 0.353, 8 modes, on a cluster 0.743" in text


@pytest.mark.reference
def test_eta_calls_and_grid_rho():
    text = run("eta_calls.py")
    assert "   5 calls: eta 0: sure 0.696, Frechet  70.74; eta 1: sure 0.616, Frechet  46.68" in text
    assert "  10 calls: eta 0: sure 0.707, Frechet  37.81; eta 1: sure 0.716, Frechet  22.33" in text
    assert " 100 calls: eta 0: sure 0.750, Frechet  25.68; eta 1: sure 0.814, Frechet  12.24" in text
    assert "1000 calls: eta 0: sure 0.737, Frechet  24.90; eta 1: sure 0.790, Frechet  11.64" in text
    text = run("grid_rho.py")
    assert "rho  1.0: error 1.5588, SW 1.114, 0 modes, on a cluster 0.006" in text
    assert "rho  2.0: error 0.2425, SW 0.288" in text and "rho  7.0: error 0.0873, SW 0.310" in text
    assert "rho  5.0: error 0.0925" in text and "rho 10.0: error 0.0938, SW 0.320" in text
    assert "rho 20.0: error 0.0915" in text


@pytest.mark.reference
def test_order_and_digit_grids():
    text = run("order.py")
    assert "51 calls: Euler 0.03406, Heun 0.01623; orders 1.08, 2.50" in text
    assert "101 calls: Euler 0.01790, Heun 0.00487; orders 0.94, 1.76" in text
    assert "201 calls: Euler 0.00912, Heun 0.00236; orders 0.98, 1.05" in text
    assert "401 calls: Euler 0.00435, Heun 0.00093; orders 1.07, 1.35" in text
    text = run("digit_grids.py")
    assert "counts: [64, 77, 62, 78, 66, 78, 62, 73, 73, 67]" in text
    assert "Frechet  30.32; counts [60, 45, 174, 171, 16," in text
    assert "Frechet  29.48; counts [57, 43, 169, 174, 15," in text
    assert "sure 0.881, Frechet 1283.61; counts [37, 23, 343, 176, 5, 20, 1, 10, 1, 84]" in text


@pytest.mark.reference
def test_budget():
    text = run("budget.py")
    for line in ("  5 calls, Heun, rho 7       : ring SW 119.688, digits Frechet 6161883.70",
                 " 11 calls, respaced ancestral: ring SW 0.249, digits Frechet  20.48",
                 " 21 calls, respaced ancestral: ring SW 0.203, digits Frechet  16.79",
                 " 21 calls, Euler, rho 7      : ring SW 0.309, digits Frechet  29.03",
                 " 21 calls, Heun, rho 7       : ring SW 0.243, digits Frechet  18.31",
                 " 51 calls, DDIM              : ring SW 0.300, digits Frechet  26.77",
                 " 51 calls, Euler, rho 7      : ring SW 0.293, digits Frechet  26.00",
                 "201 calls, respaced ancestral: ring SW 0.154, digits Frechet  10.17",
                 "201 calls, DDIM              : ring SW 0.289, digits Frechet  25.03",
                 "201 calls, Heun, rho 7       : ring SW 0.284, digits Frechet  24.32"):
        assert line in text
