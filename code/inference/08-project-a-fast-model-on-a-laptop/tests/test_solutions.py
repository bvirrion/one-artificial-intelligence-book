"""Every number in chapter 8's solutions that does not depend on the machine, recomputed; the reference tests run the
exercise scripts (they need the cached BASE, g++ and rustc) and check what they print that is not a time."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
from lab.export import floats
from lab.gpt import GPTConfig

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def size(cfg):
    return 30 + 4 * floats(cfg) + 32


def test_exercise_1_file_sizes():
    d = 128
    assert 4 * d + 4 * d * d + 2 * 4 * d * d + 4 * d + d == 12 * d * d + 9 * d == 197_760
    assert floats(GPTConfig(528, 128, 4, 4, 128, 4)) == 942_848 and size(GPTConfig(528, 128, 4, 4, 128, 4)) == 3_771_454
    assert floats(GPTConfig(528, 64, 2, 2, 64, 4)) == 171_264 and size(GPTConfig(528, 64, 2, 2, 64, 4)) == 685_118
    assert size(GPTConfig(528, 64, 1, 2, 64, 4)) == 685_118  # the heads do not count
    big = GPTConfig(128_000, 4096, 32, 32, 4096, 4)
    assert 12 * 4096**2 + 9 * 4096 == 201_363_456 and floats(big) == 7_508_992_000
    assert size(big) == 30_035_968_062 and round(size(big) / 2e9) == 15


def test_exercise_2_operations():
    d, ff, t = 128, 512, 65
    block = 4 * d * d + 2 * ff * d + 2 * t * d
    assert block == 213_248 and 4 * block + 528 * d == 920_576
    flops = 2 * 920_576
    assert round(flops / 0.09e-3 / 1e9) == 20 and round(flops / 1.1e-3 / 1e9, 1) == 1.7
    assert round(4 * 942_848 / 0.09e-3 / 1e9) == 42


def test_exercises_4_and_6_arithmetic():
    assert round((0.857 - 0.09) / 714 * 1000, 1) == 1.1 and round((0.947 - 0.09) / 714 * 1000, 1) == 1.2
    assert 4 * 2 * 128 * 128 == 131_072 and 4 * (4 * 128 * 128 + 2 * 512 * 128) + 528 * 128 == 854_016
    assert round(131_072 / 854_016, 2) == 0.15


def test_exercise_8_per_parameter():
    rows = [(274_816, 0.0275), (942_848, 0.0882), (3_458_560, 0.5455), (13_208_576, 3.4259)]
    assert [round(ms * 1e6 / p, 2) for p, ms in rows] == [0.10, 0.09, 0.16, 0.26]
    assert [round(4 * p / 1e6, 1) for p, _ in rows] == [1.1, 3.8, 13.8, 52.8]
    assert round(52.8e6 / 3.4259e-3 / 1e9) == 15


def test_problem_memory_and_bounds():
    assert 2 * 4 * 128 * 128 * 4 == 524_288 and 2 * 4 * 128 * 4 == 4_096
    without_positions = 4 * (942_848 - 128 * 128)
    assert without_positions == 3_705_856 and without_positions / (4_096 - 512) == 1_034
    assert round(241.7 / 7.4) == 33 and 2 * 2.4e-5 < 1e-4
    assert round(2.9237 - 2.5175, 2) == 0.41
    assert math.floor(2.73 / 0.097) == 28 and math.floor(4.16 / 0.075) == 55  # 28 to 56 times, rounded up at the top


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex3_accumulators.py", "eight sums, -O3 -march=haswell"),
    ("ex4_profile.py", "714 operator calls per token"),
    ("ex4_profile.py", "aten::addmm                  8 calls per token"),
    ("ex4_profile.py", "aten::mm                    17 calls per token"),
    ("ex5_batch.py", "PyTorch, batch 64:"),
    ("ex6_positions.py", "position 127:"),
    ("ex7_rust_flags.py", "[279, 104, 298, 101, 44, 281] [116, 274, 259, 279, 111, 260]"),
    ("ex8_widths.py", "  512  13,208,576"),
    ("pb_report.py", "weights 3,771,454 bytes; KV cache 524,288 bytes at the full block"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True,
                         cwd=EXERCISES.parent).stdout
    assert printed in out
    if script == "ex3_accumulators.py":
        assert out.count("tokens as at -O2: True") == 4
    if script == "ex7_rust_flags.py":
        assert out.count("[279, 104, 298, 101, 44, 281] [116, 274, 259, 279, 111, 260]") == 3
