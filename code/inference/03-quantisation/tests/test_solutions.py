"""Every number in chapter 3's solutions, recomputed. The reference tests load the cached base model."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def test_exercise_1():
    s = 0.9 / 127
    assert round(0.1234 / s) == 17 and round(17 * s, 5) == 0.12047 and round(0.1234 - 17 * s, 4) == 0.0029
    a = 1.4 / 255
    z = round(0.5 / a)
    assert z == 91 and round(0.1234 / a) + z == 113 and round(22 * a, 5) == 0.12078
    assert round(s / 2, 5) == 0.00354 and round(a / 2, 5) == 0.00275
    assert round(-91 * a, 5) == -0.49961 and round(164 * a, 5) == 0.90039


def test_exercise_2():
    matrices = 528 * 128 + 128 * 128 + 4 * 4 * 128 * 128 + 4 * 2 * 512 * 128 + 528 * 128
    assert matrices == 937_984 and 942_848 - matrices == 4_864
    assert matrices + 27 * 4 + 4 * 4_864 == 957_548
    rows = 528 + 128 + 4 * 4 * 128 + 4 * 512 + 4 * 128 + 528
    assert rows == 5_792 and matrices // 2 + 4 * rows + 4 * 4_864 == 511_616


def test_exercise_3():
    assert round(8.421 / 127, 5) == 0.06631 and round(8.591 / 255, 5) == 0.03369
    assert round(-0.170 / (8.421 / 127)) == -3 and 127 - (-3) + 1 == 131


def test_exercise_5():
    assert 127**2 == 16_129 and (2**31 - 1) // 16_129 == 133_144


def test_exercise_6():
    parts = [0.0238, 0.0079, 0.0140, 0.0231, 0.0148]
    assert round(sum(parts), 4) == 0.0836 and round(sum(parts) - 0.0238, 4) == 0.0598


def test_problem():
    assert round(48_357 / 65_536, 3) == 0.738 and round(39_372 / 65_536, 3) == 0.601
    sd = 0.948 / 11.0
    assert round(sd, 4) == 0.0862 and round(0.948 / 7, 4) == 0.1354
    assert round(7 * sd / 2, 3) == 0.302
    assert 628_864 - 600_000 == 28_864 and 937_984 * 5 // 8 == 586_240 and 586_240 + 19_456 == 605_696
    ff, rest = 524_288, 937_984 - 524_288
    assert rest == 413_696 and ff * 4 // 8 + rest * 5 // 8 + 23_168 + 19_456 == 563_328
    assert round(0.0231 + 0.0072 + 0.0014 + 0.0023 + 0.0028, 4) == 0.0368
    assert round(0.1603 / 0.524288, 2) == 0.31 and round(0.1673 / 0.067584, 2) == 2.48
    assert 67_584 // 8 == 8_448 and 524_288 // 8 == 65_536
    per_m = {"position": 0.6461 / 0.016384, "token": 1.2841 / 0.067584, "head": 0.9014 / 0.067584,
             "attention": 1.1244 / 0.262144, "feed_forward": 2.1421 / 0.524288}
    assert [round(v, 1) for v in per_m.values()] == [39.4, 19.0, 13.3, 4.3, 4.1]
    assert round(math.log(528), 2) == 6.27 and round(6.27 - 5.75, 2) == 0.52
    assert 64 * 128 * (4_096 - 1_152) == 24_117_248 and 64 * 128 * 1_152 / 2**20 == 9.0


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex4_other_text.py", "Python code  head input  -7.55 to  8.10, loss 2.4274\n"
                          "French       head input  -9.62 to  7.74, loss 2.4283\n"
                          "Hindi        head input  -9.11 to  7.95, loss 2.4281"),
    ("ex6_mixed.py", "all at 4 bits per row: +0.0890\ntoken.         kept at 8 bits (67,584 weights): +0.0608"),
    ("ex8_keys_values.py", "keys  3 bits, values  8 bits: 2.4587\nkeys  8 bits, values  3 bits: 2.4449\n"
                           "keys  2 bits, values  8 bits: 2.7071\nkeys  8 bits, values  2 bits: 2.6354"),
    ("gptq_small.py", "round to nearest  3 bits: mean relative output error 0.1887, loss 2.7568\n"
                      "GPTQ              3 bits: mean relative output error 0.1230, loss 2.6294"),
    ("pb_budget.py", "bytes 563,328; loss 2.4638, change +0.0371\nweights above the 99.9th percentile: 66"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True).stdout
    assert printed in out
