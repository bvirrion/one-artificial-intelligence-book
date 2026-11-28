"""The numbers chapter 3's solutions quote from the exercise scripts; all are counted or computed, so exact."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/03-gpu-architecture.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    return subprocess.run([sys.executable, f"exercises/{name}"], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout


def test_exercises_1_to_4():
    assert "warp 0 rows [0, 1]" in run("ex1_warps_2d.py") and "two whole rows" in SOL
    ex2 = run("ex2_sectors.py")
    assert "moved  32, ratio 4.00" in ex2 and "16, bytes read by lanes 512" in ex2 and "16 sectors for 512 bytes" in SOL
    ex3 = run("ex3_block_size.py")
    assert "1024 threads, 72 registers:  0 blocks" in ex3 and "256 threads, 72 registers:  3 blocks, 24 warps" in ex3
    assert "73\\,728 registers" in SOL and "24 warps" in SOL
    ex4 = run("ex4_uniform_branch.py")
    assert "instructions 128, SIMT efficiency 0.75" in ex4 and "instructions  96, SIMT efficiency 1.00" in ex4


def test_exercises_5_to_8():
    ex5 = run("ex5_reduction.py")
    assert "instructions  360, SIMT efficiency 0.89" in ex5 and "conflicts 105" in ex5 and "instructions  325" in ex5
    assert "105 conflicts" in SOL and "325" in SOL and "0.89" in SOL
    assert "25% of the bytes" in run("ex6_aos_soa.py") and "a quarter used; 512 sectors" in SOL
    ex7 = run("ex7_requests_in_flight.py")
    assert "67.5*" in ex7 and "90.0*" in ex7 and "need 68 and 90 warps" in SOL
    ex8 = run("ex8_decode_cache.py")
    assert "24.2" in ex8 and "3.7" in ex8 and "reach 24 a byte" in SOL and "falls to 3.7" in SOL


def test_problem():
    pb = run("pb_warps.py")
    assert "23.1 warps per SM; blocks of 256 reach it up to 80 registers" in pb
    assert "5.8 warps per SM; blocks of 256 reach it up to 255 registers" in pb
    assert "46.3 warps per SM; blocks of 256 reach it up to 40 registers" in pb
    assert "about 23 resident warps per SM" in SOL and "at most 80 registers a thread" in SOL
