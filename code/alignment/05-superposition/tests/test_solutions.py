"""Every numerical answer in the solutions file, recomputed. Scripts that train many models or read
BASE are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/05-superposition.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True)
    return out.stdout


def test_the_dimensionalities_and_the_antipodal_reads():
    c72, c144 = math.cos(math.radians(72)) ** 2, math.cos(math.radians(144)) ** 2
    assert round(c72, 4) == 0.0955 and round(c144, 4) == 0.6545
    assert round(1 + 2 * c72 + 2 * c144, 6) == 2.5 and "= 2.5$" in SOL
    relu = lambda v: max(v, 0.0)  # noqa: E731
    for x0, x1, want in ((1, 0, (1, 0)), (0, 0.6, (0, 0.6)), (1, 1, (0, 0)), (0.6, 0.4, (0.2, 0))):
        assert (round(relu(x0 - x1), 6), round(relu(x1 - x0), 6)) == want


def test_the_closed_form_losses():
    # E[min(u, v)^2] for independent uniforms on [0, 1] is 1/6
    n = 400
    grid = [(i + 0.5) / n for i in range(n)]
    assert abs(sum(min(u, v) ** 2 for u in grid for v in grid) / n**2 - 1 / 6) < 1e-4
    assert round(0.5**2 * 2 / 6, 3) == 0.083 and "= 0.083$" in SOL


def test_the_weekend_arithmetic():
    tail = sum(0.9**i for i in range(5, 20))
    assert round(tail, 3) == 4.689 and round(tail / 12, 3) == 0.391
    var = lambda p: p / 3 - p**2 / 4  # noqa: E731
    assert round(var(1.0), 3) == 0.083 and round(var(2 / 3), 3) == 0.111
    assert round(tail * var(0.7), 3) == 0.520 and "0.520 at 0.30" in SOL
    assert round(0.1 / 1.9, 3) == 0.053 and "$S > 0.1/1.9 = 0.053$" in SOL
    assert round(0.9**5, 3) == 0.590 and round(0.41 / 1.59, 3) == 0.258
    assert round(0.9**4, 2) == 0.66 and round(0.7**19, 4) == 0.0011 and round(0.9**19, 3) == 0.135
    r = 0.9
    p = (r / 3) / ((1 + r) / 6 + r / 4)
    assert round(p, 3) == 0.554 and round(1 - p, 3) == 0.446 and "$S > 0.446$" in SOL


def test_the_closed_form_grid_matches_the_measured_one():
    out = run("closed_form.py").splitlines()
    measured = (HERE / "outputs/s09_phase.txt").read_text().splitlines()[2:9]
    cells = [c for line in out[1:] for c in line.split("|")[1].split()]
    real = [c for line in measured for c in line.split("|")[1].split()]
    agree = sum(a == b for a, b in zip(cells, real, strict=True))
    assert cells.count("tie") == 1 and agree == 62 and "all 62 cells" in SOL


@pytest.mark.reference
def test_importance07():
    out = run("importance07.py")
    assert "importance 0.7^i: stored at sparsity 0.000: 5, 0.700: 7, 0.900: 10, 0.970: 10, " \
           "0.990: 11, 0.999: 13" in out


@pytest.mark.reference
def test_starts():
    out = run("starts.py")
    assert "sparsity 0.50: antipodal 11 (best loss 0.0599); one feature 21 (best loss 0.0960)" in out
    assert "sparsity 0.99: antipodal 14 (best loss 0.0000); one feature 18 (best loss 0.0010)" in out


@pytest.mark.reference
def test_rotate():
    out = run("rotate.py")
    assert "largest change of output 7.2e-07" in out and "largest change of output 3.3e+00" in out


@pytest.mark.reference
def test_blocks():
    out = run("blocks.py")
    for line in ("    0                        6               15                47",
                 "    3                       10                7               264"):
        assert line in out


@pytest.mark.reference
def test_hidden_relu():
    out = run("hidden_relu.py")
    assert "    0.00                5               0            2        3" in out
    assert "    0.99               10               0            0        5" in out


@pytest.mark.reference
def test_packing():
    out = run("packing.py")
    assert "seed 0: six or more stored at every sparsity from 0.35" in out
    assert "seed 1: six or more stored at every sparsity from 0.40" in out
    assert "  0.05  [5, 5, 5, 6]   6  0.4252   1.00 0.84 0.54 0.19 0.06" in out
    assert "  0.30  [5, 5, 5, 5]   5  0.5195   1.01 1.01 0.22 0.04 0.01" in out
