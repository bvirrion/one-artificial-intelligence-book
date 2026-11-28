"""What chapter 2's steps claim that holds on any machine: the simulated counts of s06 and s07, and the C++ steps
build and print the same sums in both orders. Timings are not checked here (test_prose_numbers checks the captures)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
needs_gxx = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")


def py(step):
    return subprocess.run([sys.executable, f"steps/{step}"], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout


def test_simulated_two_orders():
    out = py("s06_cachesim.py").splitlines()
    assert out[0] == "row order" and "65,536 lines read" in out[4]
    assert out[5] == "column order" and "1,048,576 lines read" in out[9]


def test_padding_removes_conflicts():
    rows = {tuple(line.split()[:2]): [float(x) for x in line.split()[3:]] for line in py("s07_orders_counted.py").splitlines()[1:]}
    assert rows[("256", "256")][0] == 1.0 and rows[("256", "272")][0] == 0.062
    assert rows[("4096", "4096")] == [1.0, 1.0, 1.0] and rows[("4096", "4112")] == [1.0, 0.062, 0.062]


@needs_gxx
def test_both_orders_give_the_same_sum(tmp_path):
    src = (HERE / "steps/s01_two_orders.cpp").read_text().replace("constexpr int N = 4096;", "constexpr int N = 256;")
    (tmp_path / "small.cpp").write_text(src)
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(tmp_path / "small"), str(tmp_path / "small.cpp")], check=True)
    out = subprocess.run([str(tmp_path / "small")], capture_output=True, text=True, check=True).stdout.splitlines()
    assert out[0].split()[-1] == out[1].split()[-1] == str(sum(k % 7 for k in range(256 * 256)))
