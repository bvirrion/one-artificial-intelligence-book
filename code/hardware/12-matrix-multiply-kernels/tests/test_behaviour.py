"""What chapter 12's steps claim that holds on any machine: every kernel computes the exact
checksum at every size, including sizes that are not multiples of the tiles; the kernel without
edge cases is right only on multiples of 48; and the counted steps print what the text says.
Timings are not checked here (test_prose_numbers checks the captures)."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
needs_gxx = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")


def exact_checksum(n):
    q = np.arange(n * n, dtype=np.int64)
    a = ((q + 2 * (q // n)) % 4).reshape(n, n)
    b = ((3 * q + q // n) % 4).reshape(n, n)
    return int(a.sum(0) @ b.sum(1))


def build(tmp, src, flags=("-O2",)):
    exe = tmp / src.replace(".", "_")
    subprocess.run(["g++", "-std=c++20", *flags, "-o", str(exe), f"steps/{src}"], cwd=HERE,
                   check=True)
    return exe


def checksums(exe, *sizes):
    out = subprocess.run([str(exe), *map(str, sizes)], capture_output=True, text=True,
                         check=True).stdout.splitlines()
    return [int(line.split("checksum ")[1].split()[0].rstrip(",")) for line in out]


@needs_gxx
def test_kernels_are_exact(tmp_path):
    sizes = (1, 5, 6, 7, 16, 17, 97, 121, 250)
    micro = checksums(build(tmp_path, "s07_microkernel.cpp"), *sizes)
    assert micro == [exact_checksum(n) for n in sizes]
    assert checksums(build(tmp_path, "s01_naive.cpp"), 97) == [exact_checksum(97)]
    blocked = checksums(build(tmp_path, "s04_blocked.cpp", ("-O3", "-mavx2", "-mfma")), 100)
    assert set(blocked) == {exact_checksum(100)}


@needs_gxx
def test_no_edges_fails_off_multiples(tmp_path):
    out = subprocess.run([str(build(tmp_path, "s08_no_edges.cpp"))], capture_output=True,
                         text=True, check=True).stdout.splitlines()
    assert [line.split()[-1] for line in out] == ["equal", "WRONG", "WRONG"]
    assert exact_checksum(960) == 9 * 960**3 // 4


def py(step):
    return subprocess.run([sys.executable, f"steps/{step}"], cwd=HERE, capture_output=True,
                          text=True, check=True).stdout


def test_counted_steps():
    gpu = py("s14_gpu_view.py")
    assert "64.0 FLOP per byte" in gpu and "1365 FLOP per byte" in gpu and "2.18" in gpu
