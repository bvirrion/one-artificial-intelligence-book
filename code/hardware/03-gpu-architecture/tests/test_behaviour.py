"""What chapter 3's steps claim, on lab.gpusim: every kernel is correct, and the counts the text builds on hold."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def py(path):
    return subprocess.run([sys.executable, path], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout.splitlines()


def test_first_kernel_and_ids():
    out = py("steps/s01_first_kernel.py")
    assert out[0] == "matches numpy: True"
    counts = dict(line.split() for line in out[1:])
    assert counts["warps"] == "8" and counts["warp_instructions"] == "24" and counts["global_load_sectors"] == "32"
    assert py("steps/s02_ids.py")[-1] == "4 warps for 80 threads: 48 lanes idle"


def test_divergence_and_coalescing():
    straight, branchy = py("steps/s03_divergence.py")
    assert "warp instructions  64" in straight and "efficiency 1.00" in straight
    assert "warp instructions 128" in branchy and "efficiency 0.75" in branchy
    rows = [line.split() for line in py("steps/s04_coalesced.py")[1:]]
    assert [int(r[3]) for r in rows] == [4, 8, 16, 32, 32, 32]


def test_transpose_and_banks():
    naive, tiled = py("steps/s06_shared_transpose.py")
    assert "correct True" in naive and "store sectors 4096" in naive
    assert "correct True" in tiled and "store sectors  512" in tiled
    narrow, padded = py("steps/s07_banks.py")
    assert "wavefronts 4224" in narrow and "bank conflicts 3968" in narrow
    assert "wavefronts  256" in padded and "bank conflicts    0" in padded


def test_exercise_kernels_are_correct():
    assert all("sum 32640" in line for line in py("exercises/ex5_reduction.py"))
    aos, soa = py("exercises/ex6_aos_soa.py")
    assert "load sectors  512" in aos and "load sectors  128" in soa
