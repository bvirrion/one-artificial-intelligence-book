"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
TPC = 26_348 / 57_659


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True).stdout


def bits_per_char(loss):
    return loss * TPC / math.log(2)


def test_units():
    assert round(math.exp(3.691), 1) == 40.1 and round(3.691 / math.log(2), 3) == 5.325
    assert round(bits_per_char(3.691), 3) == 2.433 and round(math.exp(3.011), 1) == 20.3
    assert round(3.011 / math.log(2), 3) == 4.344 and round(bits_per_char(3.011), 3) == 1.985
    assert round(math.log2(79), 2) == 6.30 and bits_per_char(3.011) < math.log2(79) / 3


def test_add_k_and_backoff_arithmetic():
    assert round(0.1 / 71.2, 4) == 0.0014 and round(50.6 / 71.2, 3) == 0.711
    assert round(100 / 51_220, 5) == 0.00195 and round(50_600 / 51_220, 3) == 0.988
    assert round(1.6 / 33, 4) == 0.0485 and round(1000.6 / 3030, 4) == 0.3302
    assert 100 * 512 * 512 == 26_214_400


def test_problem_numbers():
    assert round(math.exp(5.257)) == 192 and round(math.exp(3.445), 1) == 31.3
    assert [round(bits_per_char(x), 3) for x in (6.238, 5.257, 3.691, 3.445, 3.011)] == [4.112, 3.466, 2.433, 2.271, 1.985]
    assert round(math.log(512), 3) == 6.238 and round(math.log(528), 3) == 6.269
    assert round(5.289 - 5.257, 3) == 0.032 and round(3.641 - 3.691, 3) == -0.05
    assert round(2.900 - 3.445, 3) == -0.545 and round(2.566 - 3.011, 3) == -0.445
    half = (3.065 - 2.959) / 2
    scaled = half * math.sqrt(26_348 / 405_583)
    assert round(half, 3) == 0.053 and round(math.sqrt(26_348 / 405_583), 3) == 0.255 and round(scaled, 4) == 0.0135
    assert 3.5 < 0.05 / scaled < 4
    assert round((0.023 / 0.005) ** 2) == 21 and round((0.023 / 0.005) ** 2 * 26_348, -4) == 560_000
    assert round((0.0275 / 0.005) ** 2 * 26_348, -5) == 800_000
    assert round((0.449 - 0.418) / 2, 3) == 0.016 and round(3.011 - 2.99, 3) == 0.021


def test_leave_one_out_mean():
    rows = [(33366, 2.388), (176195, 2.472), (37890, 2.649), (34241, 2.573), (68024, 2.610), (55867, 2.852)]
    assert round(sum(n * x for n, x in rows) / sum(n for n, _ in rows), 3) == 2.566
    assert [round(b - a, 3) for a, b in ((2.472, 3.182), (2.388, 2.924), (2.649, 2.866))] == [0.71, 0.536, 0.217]


@pytest.mark.reference
def test_exercise_scripts():
    out = script("backoff_grid.py")
    assert "chosen on the fitting split: (6, 30)" in out and "6      4.146  3.539  3.139  3.011" in out
    assert "2      3.740  3.712  3.685  3.672  3.692  3.780" in out
    out = script("bootstrap.py")
    assert "back-off        3.011  95% interval 2.970 to 3.051, 131 blocks" in out
    assert "back-off        3.011  95% interval 2.959 to 3.065, 13 blocks" in out
    assert "bigram          3.691  95% interval 3.667 to 3.713" in out and "interval 0.418 to 0.449" in out
    out = script("em_base.py")
    assert "[0.    0.124 0.826 0.049 0.   ]" in out and "next token never seen after it 0.256" in out
    out = script("fit_leak.py")
    assert "loss 3.4448" in out and "loss 3.4446" in out
    out = script("leave_one_out.py")
    assert "quant          176195              2.472       3.182" in out
