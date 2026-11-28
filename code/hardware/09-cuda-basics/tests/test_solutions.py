"""The numbers chapter 9's solutions quote. Everything here is counted or computed, so exact;
the nvcc sweep is skipped where nvcc is missing (CI)."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/09-cuda-basics.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
NO_NVCC = shutil.which("nvcc") is None and not Path("/usr/local/cuda/bin/nvcc").exists()


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE,
                         capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def test_grids_and_indices():
    ex1 = run("ex1_grid_sizes")
    for idle in ("127 idle", "255 idle", "1023 idle", "352 idle"):
        assert idle in ex1
    assert "1280 threads, 1025 written, 40 warps" in ex1 and "1,280 threads launched" in SOL
    ex2 = run("ex2_index_2d")
    assert "block (1, 4), thread (13, 5), warp 5, lane 13" in ex2 and "idle 1876" in ex2


def test_sass_and_transfers():
    ex3 = run("ex3_sass_count")
    assert "instructions: 16" in ex3 and "IMAD 3" in ex3 and "LDG 2" in ex3
    ex4 = run("ex4_transfer_breakeven")
    assert "from 445 passes" in ex4 and "445 passes" in SOL
    assert "= 3714" in ex4 and "ratio 1.10" in ex4 and "ratio 2.21" in ex4


def test_races_occupancy_atomics():
    ex5 = run("ex5_schedules")
    assert "20 distinct sums, 0 right, races 508" in ex5 and "races 384" in ex5
    assert "thread 75 of block 0 wrote it" in ex5 and "thread 11 of block 0 read it" in ex5
    ex6 = run("ex6_occupancy")
    assert "96 registers: 16 warps per SM, 25.0%" in ex6
    assert "128 registers: 16 warps per SM, 25.0%" in ex6
    assert "40 KiB shared, 9 registers: 4 blocks, 50.0%, limited by shared" in ex6
    ex7 = run("ex7_atomics")
    assert "1000 atomics, 1 distinct" in ex7 and "1000 atomics, 4 distinct" in ex7


def test_problem_counts():
    pb = run("pb_reductions")
    for row in ("modulo 1472 0.891 380 601 0 36 0", "strided 1588 0.987 100 601 420 36 0",
                "sequential 1332 0.985 100 181 0 36 0", "shuffles 948 0.963 4 36 0 4 180"):
        assert row in pb
    assert round((1 - 948 / 1588) * 100) == 40 and "40\\,\\% fewer" in SOL


@pytest.mark.skipif(NO_NVCC, reason="needs nvcc")
def test_nvcc_numbers():
    ex8 = run("ex8_spill_sweep")
    for line in ("cap 24: 24 registers, 228 bytes spilled",
                 "cap 64: 64 registers, 12 bytes spilled",
                 "cap 72: 70 registers, 0 bytes spilled, occupancy 37.5%"):
        assert line in ex8
    pb = run("pb_reductions")
    assert "ptxas strided : 12 registers" in pb
    assert "ptxas shuffles : 14 registers, 32 bytes" in pb
