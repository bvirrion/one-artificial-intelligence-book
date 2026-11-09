"""Every number in chapter 4's solutions, recomputed. The reference tests load the cached base model."""
import subprocess
import sys
from pathlib import Path

import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"
FIGDATA = Path(__file__).resolve().parents[4] / "figdata" / "inference" / "04-pruning-and-sparsity"


def test_exercise_1():
    assert 4 * 513 == 2_052 and 4 * 512 * 128 == 262_144
    z = (262_144 - 2_052) // 8
    assert z == 32_511 and 8 * (z + 1) + 2_052 > 262_144 and round(100 * (1 - z / 65_536), 2) == 50.39
    assert 8 * 65_536 + 2_052 == 526_340 and (7_300 - 2_052) // 8 == 656 and round(1 - 656 / 65_536, 3) == 0.990
    assert (263_644 - 2_052) / 8 == 32_699 and round(1 - 32_699 / 65_536, 3) == 0.501
    assert 263_644 - 262_144 == 1_500


def test_exercise_2():
    per_block = 128 * 128 + 128 + 128 * 128
    assert per_block == 32_896 and 4 * per_block == 131_584 and 942_848 - 131_584 == 811_264
    assert round(4 * 2 * 128 * 128 / 937_984, 3) == 0.140 and round(2.8654 - 2.4267, 4) == 0.4387


def test_exercise_2_figure():
    rows = dict(line.split(",")[:2] for line in (FIGDATA / "loss_sparsity.csv").read_text().split()[1:])
    assert round(float(rows["0.10"]) - 2.4267, 4) == 0.0005 and round(float(rows["0.20"]) - 2.4267, 4) == 0.0057


def test_exercise_5():
    assert round(0.0011 + 0.0035 + 0.0136 + 0.0076, 4) == 0.0258 and round(0.0386 / 0.0258, 1) == 1.5
    assert 4 * 128 * 128 == 65_536


def test_exercise_4():
    assert round(0.0258 + 0.0006, 4) == 0.0264


def test_exercise_6():
    assert round(2.5591 - 2.4519, 3) == 0.107 and round(2.5283 - 2.4519, 3) == 0.076
    assert round(2.5591 - 2.5283, 3) == 0.031 and round(0.031 / 0.007) == 4


def test_exercise_7():
    dense = (3.7308, 3.7167, 3.7241)
    half = ((3.7286, 3.8308), (3.7150, 3.8170), (3.7322, 3.8237))
    assert [t < d for (t, _), d in zip(half, dense, strict=True)] == [True, True, False] and round(3.7322 - 3.7241, 3) == 0.008
    assert [round(r - t, 2) for t, r in half] == [0.10, 0.10, 0.09]
    most = ((4.8298, 4.8876), (4.9654, 4.9829), (4.9752, 4.9901))
    assert [round(t - d, 2) for (t, _), d in zip(most, dense, strict=True)] == [1.10, 1.25, 1.25]
    assert [round(r - t, 3) for t, r in most] == [0.058, 0.018, 0.015]


def test_exercise_8():
    assert round(3.8592 - 2.4267, 2) == 1.43


def test_problem():
    assert (65_536 - 2_052) // 3 == 21_161 and round(100 * (1 - 21_161 / 65_536), 1) == 67.7
    assert (65_536 - 1_026) // 3 == 21_503 and round(100 * (1 - 21_503 / 65_536), 1) == 67.2
    z90 = round(0.1 * 65_536)
    assert z90 == 6_554 and 8 * z90 + 2_052 == 54_484 and round(54_484 / 262_144, 2) == 0.21
    nonzeros = [(263_644 - 2_052) // 8, (158_644 - 2_052) // 8, (54_972 - 2_052) // 8]
    assert nonzeros == [32_699, 19_574, 6_615]
    ns = [1000 * t / z for t, z in zip((24.90, 13.16, 4.63), nonzeros, strict=True)]
    assert [round(v, 2) for v in ns] == [0.76, 0.67, 0.70]
    assert round(4.4 / 0.0007, -2) == 6_300 and round(100 * (1 - 6_286 / 65_536), 1) == 90.4
    assert round(262_144 / 4.4e-6 / 1e9) == 60
    assert round(2.8153 - 2.5283, 3) == 0.287 and round(2.8153 - 2.4267, 3) == 0.389
    assert round(1 - 35.36 / 37.78, 2) == 0.06
    d, t = 128, 64  # half the window: the mean context of a causal prefill of 128
    attention, feed_forward = 4 * d * d + 2 * t * d, 8 * d * d
    assert 4 * d * d == 65_536 and feed_forward == 131_072
    assert 4 * attention / 4 / (4 * (attention + feed_forward) + 528 * d) < 0.1


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex4_prune_quantise.py", "pruned 30%: +0.0258; 8 bits per row alone: +0.0006; both: +0.0265\n"
                              "zeros after quantising: 30.0%\nbytes: 8-bit dense per row 980,608; CSR with 8-bit "
                              "values, 16-bit columns, 32-bit row starts and per-row scales 2,035,667"),
    ("ex3_still_zero.py", "weights still 0: 23,173\n  token.weight                  23,173  (100.0% of them)\n"
                          "token rows with a zero: 182; of those, ids that never occur in the training text: 180, "
                          "of which reserved ids 512-527: 16"),
    ("ex5_remove_heads.py", "block 1's heads masked: +0.0386; removed: +0.0386"),
    ("ex6_two_rounds.py", "two rounds: zeros 50.0%, loss 2.5591"),
    ("ex7_ticket_sparsity.py", "(50% of matrix weights pruned, 600 steps each)\n   1  3.7308            3.7286          3.8308\n"
                               "   2  3.7167            3.7150          3.8170\n   3  3.7241            3.7322          3.8237\n"
                               "seed  dense   ticket (rewound)  random re-init   (95% of matrix weights pruned, 600 steps "
                               "each)\n   1  3.7308            4.8298          4.8876\n"
                               "   2  3.7167            4.9654          4.9829\n   3  3.7241            4.9752          4.9901"),
    ("ex8_ninety.py", "pruned 90%: loss 5.7669\nafter 300 steps: zeros 90.0%, loss 4.2875\n"
                      "after 1,200 steps: zeros 90.0%, loss 3.8592"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True).stdout
    assert printed in out
