"""The exact numbers chapter 25's solutions quote, rerun: the Verilog exercises under Icarus and
Verilator (skipped without them), the placement and pipeline exercises and the weekend problem
in Python, and ex1 and ex2 as arithmetic."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/25-chip-design-for-ml-engineers.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
ENV = dict(os.environ, OMP_NUM_THREADS="1", PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")
needs_iverilog = pytest.mark.skipif(not shutil.which("iverilog"), reason="no iverilog")
needs_verilator = pytest.mark.skipif(not shutil.which("verilator"), reason="no verilator")


def run(name):
    cmd = ["bash", f"exercises/{name}"] if name.endswith(".sh") else [sys.executable, f"exercises/{name}"]
    out = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, check=True, env=ENV).stdout
    return " ".join(out.split())


def test_by_hand():
    assert 4096 * 2**14 == 2**26 and 2**26 > 2**26 - 1 and 2**27 - 1 >= 2**26  # 28 bits with the sign
    assert (2**31 - 1) // 2**14 == 131071 and "131,071" in SOL
    assert 320 / 64 == 5 and 40 / 16 == 2.5 and "five 4-bit multipliers" in SOL and "2.5 times shorter" in SOL


@needs_iverilog
def test_lengths_and_saturation():
    ex3 = run("ex3_lengths.sh")
    for n, length, ok in ((256, 4, 256), (128, 8, 125), (64, 16, 56), (32, 32, 28), (16, 64, 12)):
        assert f"{n} dot products of {length} pairs: {ok} equal" in ex3
    assert "of 8, 125 of 128; of 16, 56 of 64; of 32, 28 of 32; of 64, 12 of 16" in SOL
    ex8 = run("ex8_saturate.sh")
    assert "64 dot products of 16 pairs: 64 equal" in ex8
    assert "simulator 2,147,483,647, Python 2,147,500,032, off by 16,385" in ex8
    assert "gives 2,147,483,647" in SOL and "off by 16,385" in SOL


@needs_iverilog
@needs_verilator
def test_unsigned():
    ex4 = run("ex4_unsigned.sh")
    assert ex4.startswith("lint: clean") and "64 dot products of 16 pairs: 64 equal" in ex4
    assert "64 dot products of 16 pairs: 0 equal" in ex4 and "0 of 64 right" in SOL


def test_cuts_seeds_budget():
    ex5 = run("ex5_cuts.py")
    for k, slow, ff in ((0, 88, 0), (1, 59, 152), (2, 48, 289), (3, 43, 456)):
        assert f"{k} registers: stages" in ex5 and f"slowest {slow}, flip-flops {ff}" in ex5
    assert [f"{88 / s:.2f}" for s in (59, 48, 43)] == ["1.49", "1.83", "2.05"]
    assert "1.49, 1.83 and 2.05 times faster, for 152, 289 and 456 flip-flops" in SOL
    ex6 = run("ex6_seeds.py")
    gaps = [float(g) for g in re.findall(r"greedy \+([\d.]+)%", ex6)]
    assert len(gaps) == 5 and min(gaps) == 8.1 and max(gaps) == 19.9 and "from 8.1 to 19.9" in SOL
    ex7 = run("ex7_budget.py")
    assert "250 moves: annealing [176, 171, 179], greedy 161: annealing wins 0 of 3" in ex7
    assert "1000 moves: annealing [161, 155, 157], greedy 161: annealing wins 2 of 3" in ex7
    assert "2000 moves: annealing [153, 155, 150], greedy 161: annealing wins 3 of 3" in ex7
    assert "20000 moves: annealing [149, 144, 144]" in ex7 and "144 to 149" in SOL


def test_area_problem():
    pb = run("pb_area.py")
    assert "width^2.18 from 4 to 24 bits; 6n^2 - 8n exactly: True" in pb
    for name, gates, per in (("int4", 144, "11.44"), ("int8", 480, "3.43"), ("bf16 significand", 440, "3.75"),
                             ("fp16 significand", 758, "2.17"), ("int16", 1648, "1.00"),
                             ("fp32 significand", 3384, "0.49")):
        assert re.search(rf"{name} .*= +{gates} gates; +{per} per int16 MAC", pb), name
    assert "11.44, 3.43, 3.75, 2.17, 1.00 and 0.49" in SOL and "80 of the int4 MAC's 144 gates, 55.6" in SOL
    assert f"{80 / 144:.1%}" == "55.6%" and f"{758 / 440:.2f}" == "1.72" and "1.72 times as many fit" in SOL
