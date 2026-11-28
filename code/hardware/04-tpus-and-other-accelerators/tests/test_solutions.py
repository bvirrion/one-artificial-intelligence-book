"""The numbers chapter 4's solutions quote from the exercise scripts; all are counted or computed, so exact."""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/04-tpus-and-other-accelerators.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    return subprocess.run([sys.executable, f"exercises/{name}"], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout


def test_exercises_1_to_4():
    assert [int(line.split()[3]) for line in run("ex1_beats.py").splitlines()] == [7, 8, 9, 10, 11, 14]
    ex2 = run("ex2_reads.py")
    assert "256 times fewer" in ex2 and "2 times fewer" in ex2
    ex3 = run("ex3_pad_both.py")
    assert "129 x 129: 4 tile(s), 74.6% padding" in ex3 and "127 x 127: 1 tile(s),  1.6% padding" in ex3
    assert "74.6\\,\\%" in SOL and "1.6\\,\\%" in SOL
    ex4 = run("ex4_jouppi_table.py")
    assert "MLP0             200   14.8%      12.5%" in ex4 and "LSTM0             64    4.7%       8.2%" in ex4


def test_exercises_5_to_8():
    ex5 = run("ex5_double_buffer.py")
    assert "waiting  2552 (simulated 2552), double-buffered  2168 (simulated 2168)" in ex5
    assert "4\\,510 at 1\\,000" in SOL
    ex6 = run("ex6_accumulator_bits.py")
    assert "int24: K up to 511" in ex6 and "int32: K up to 131,071" in ex6
    ex7 = run("ex7_bigger_array.py")
    assert "12,143 beats = 17.3 us" in ex7 and "21,588 beats = 30.8 us" in ex7 and "30.8 microseconds" in SOL
    ex8 = run("ex8_gemm_on_a100.py")
    assert "0.441 ms" in ex8 and "101 MB, 0.065 ms" in ex8 and "0.441\\,ms" in SOL


def test_problem():
    pb = run("pb_batch.py")
    assert "n = 128, M = 2285: utilisation 0.89996" in pb and "n = 128, M = 2286: utilisation 0.90000" in pb
    assert "weights 128 x 129: utilisation 0.45352" in pb and "2\\,286 for $n = 128$" in SOL
