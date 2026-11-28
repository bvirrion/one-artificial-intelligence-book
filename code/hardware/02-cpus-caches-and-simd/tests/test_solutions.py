"""Every number in chapter 2's solutions, recomputed or checked against the exercise scripts. Exercises 1, 2, 4, 5,
6 and 7 are exact; 3, 8 and the problem are measured and marked `reference`, checked within the solutions' bands."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EX = HERE / "exercises"
SOL = " ".join((ROOT / "parts/hardware/solutions/02-cpus-caches-and-simd.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
needs_gxx = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")


def run(script):
    cmd = ["bash", script] if script.endswith(".sh") else [sys.executable, script]
    return subprocess.run(cmd, cwd=EX, capture_output=True, text=True, check=True, timeout=600).stdout


def cpp(name, tmp_path):
    exe = tmp_path / name
    subprocess.run(["g++", "-std=c++20", "-O2", "-o", str(exe), str(EX / f"{name}.cpp")], check=True)
    return subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=600).stdout


def nums(line):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", line)]


def test_exact_exercises():
    out = run("ex1_sets.py")
    assert "steps  16 lines, visits  4 of 64 sets, holds at most  48" in out
    assert "steps  17 lines, visits 64 of 64 sets, holds at most 768" in out and "holds at most  12" in out
    out = run("ex2_littles_law.py")
    lat, bw = nums(out.splitlines()[0])[:2]
    assert (lat, bw) == (153.4, 22.9) and "about 55 lines" in SOL and "about 0.42\\,GB/s" in SOL
    assert "3,519 bytes, 55 lines" in out
    out = run("ex4_transpose_counted.py")
    for printed in ("naive       L1 misses 1.062", "tiles of 8  L1 misses 0.188", "tiles of 16 L1 misses 0.125",
                    "tiles of 32 L1 misses 1.062"):
        assert printed in out
    assert out.count("L2 misses 0.125") == 4 and "the naive transpose misses L1 about once an element, 1.062" in SOL
    out = run("ex5_prefetch.py")
    assert "address order prefetch on : L1 misses 16,384 of 32,768" in out
    assert "random order  prefetch on : L1 misses 31,965 of 32,768, prefetches 31,232" in out
    assert "misses 31\\,965 times even with the prefetcher, which brought in 31\\,232 lines" in SOL
    out = run("ex6_conflict.py").splitlines()
    assert [nums(line)[-1] for line in out] == [1.0, 0.062, 0.062]


@needs_gxx
def test_restrict_lie():
    plain, lie = run("ex7_restrict_lie.sh").splitlines()
    assert nums(plain) == [float(k) for k in range(2, 14)]
    assert nums(lie) == [2.0] * 8 + [3.0] + [2.0] * 3 and "2, 2, \\dots, 2, 3, 2, 2, 2" in SOL


@pytest.mark.reference
@needs_gxx
def test_measured(tmp_path):
    lines = cpp("ex3_transpose", tmp_path).splitlines()
    naive, t8, t16, t32 = (nums(line) for line in lines)
    assert naive[0] > 2.5 * min(t8[1], t16[1]) and t32[1] > min(t8[1], t16[1])
    assert all("same result: yes" in line for line in lines[1:])
    acc = [nums(line) for line in cpp("ex8_accumulators", tmp_path).splitlines()]
    per_add = {int(v[0]): v[2] for v in acc}
    assert 1.6 < per_add[1] / per_add[2] < 2.4 and all(3 < per_add[1] / per_add[k] < 5 for k in (4, 8, 16))
    sums = {int(v[0]): v[3] for v in acc}
    assert sums[1] == sums[4] == 8.8951082 and sums[2] == 8.8951092 and sums[8] == sums[16] == 8.8951044
    grid = cpp("pb_mountain", tmp_path).splitlines()
    rows = {int(nums(line)[0]): nums(line)[1:] for line in grid[1:-1]}
    assert rows[65536][4] < rows[65536][0] / 3 and rows[65536][6] < rows[65536][4] / 2.5
    assert rows[16][0] > rows[65536][0]
