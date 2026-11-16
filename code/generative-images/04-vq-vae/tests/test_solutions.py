"""Every numerical answer in the solutions file, recomputed: arithmetic here, runs as `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)],
                          capture_output=True, text=True, check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_merged_code():
    gap = 4 * math.sin(math.pi / 8)
    per_point = (gap / 2) ** 2 + 0.02
    assert f"{gap:.3f}" == "1.531" and f"{gap / 2:.3f}" == "0.765" and f"{per_point:.3f}" == "0.606"
    assert f"{513 / 2000 * per_point:.3f}" == "0.155" and round(100 * 0.155 / 0.166) == 93


def test_exercise_2_bits():
    assert 128 * 128 * 3 * 8 == 393216 and 32 * 32 * 9 == 9216 and f"{393216 / 9216:.2f}" == "42.67"
    assert f"{6272 / 441:.1f}" == "14.2"
    assert [round(49 * math.log2(k)) for k in (47, 509, 28.5, 320.8)] == [272, 441, 237, 408]
    assert 0.38 < 1 - 272 / 441 < 0.42 and 0.38 < 1 - 237 / 408 < 0.43



def test_exercise_7_bias():
    # the plug-in bias of a mutual-information estimate: (cells - 1) / (2 N ln 2) bits
    assert 0.15 < (501 * 10 - 1) / (2 * 20000 * math.log(2)) < 0.19
    assert [round(a - b, 2) for a, b in ((1.23, 0.16), (0.97, 0.16), (0.77, 0.17), (0.66, 0.05))] == \
        [1.07, 0.81, 0.6, 0.61]


@pytest.mark.reference
def test_exercise_4_script():
    text = run("dead_2d.py")
    assert "round 0: dead codes [5]" in text and "round 1: dead codes []" in text
    assert "after reset 0  error 0.165  points per code  136  206  260  278  250  120  237  513" in text


@pytest.mark.reference
def test_exercise_6_script():
    text = run("top_code.py")
    assert text.startswith("code 46:") and "0.88 0.43 0.29 0.24 0.22 0.32 0.78" in text
    assert "0.61 0.26 0.18 0.19 0.22 0.24 0.54" in text and "mean grey value of 0.000" in text


@pytest.mark.reference
def test_exercise_7_script():
    text = run("code_meaning.py")
    for line in ("corner (0, 0)        codes seen  166  information about the class 0.66 bits (shuffled labels 0.05)",
                 "edge (0, 3)          codes seen  462  information about the class 1.23 bits (shuffled labels 0.16)",
                 "centre (3, 3)        codes seen  501  information about the class 0.77 bits (shuffled labels 0.17)",
                 "lower middle (5, 3)  codes seen  482  information about the class 0.97 bits (shuffled labels 0.16)"):
        assert line in text


@pytest.mark.reference
def test_exercise_8_script():
    text = run("st_bias.py")
    for line in (" 0.004 to  0.143     500          0.630                  0.71",
                 " 0.143 to  0.438     500          0.155                  0.52",
                 " 0.438 to  1.265     500          0.885                  0.81",
                 " 1.265 to  2.163     500          0.147                  0.57"):
        assert line in text


ROWS = {("plain", 16): (0.0093, 16, 12.5, 179), ("plain", 64): (0.0076, 35, 23.3, 223),
        ("plain", 256): (0.0068, 64, 43.8, 267), ("plain", 512): (0.0073, 47, 28.5, 237),
        ("plain", 1024): (0.0075, 35, 23.4, 223), ("reset", 16): (0.0098, 16, 14.1, 187),
        ("reset", 64): (0.0069, 64, 47.3, 273), ("reset", 256): (0.0060, 256, 170.7, 363),
        ("reset", 512): (0.0058, 509, 320.8, 408), ("reset", 1024): (0.0058, 993, 543.7, 445)}
SIZES = (16, 64, 256, 512, 1024)


def test_exercise_5_scales():
    assert f"{math.sqrt(16 / 3) / 512:.4f}" == "0.0045" and 80 < 0.370 / 0.0045 < 85
    assert 10 < 4 / 0.370 < 11 and 0.0892 > 0.0860


def test_problem_usage_and_fit():
    assert [round(100 * ROWS["reset", k][1] / k) for k in SIZES] == [100, 100, 100, 99, 97]
    assert [round(100 * ROWS["reset", k][2] / k) for k in SIZES] == [88, 74, 67, 63, 53]
    assert f"{math.log(543.7 / 47.3) / math.log(16):.2f}" == "0.88"
    assert f"{math.log(170.7 / 47.3) / math.log(4):.2f}" == "0.93"
    assert f"{math.log(543.7 / 170.7) / math.log(4):.2f}" == "0.84"
    for row in ROWS.values():
        assert round(49 * math.log2(row[2])) == row[3]


def test_problem_budget():
    assert [f"{ROWS['reset', k][2] / ROWS['plain', k][2]:.1f}" for k in SIZES] == \
        ["1.1", "2.0", "3.9", "11.3", "23.2"]
    assert round(980000 / 320.8) == 3055 and round(980000 / 543.7) == 1802 and round(980000 / 170.7) == 5741
    assert 445 - 363 == 82 and 445 - 408 == 37 and round(100 * (0.0060 / 0.0058 - 1)) == 3
    ok = [key for key, row in ROWS.items() if row[0] <= 0.0060]
    assert min(ok, key=lambda key: key[1]) == ("reset", 256)


@pytest.mark.reference
def test_exercise_5_script():
    text = run("init_scale.py")
    assert "untrained encoder outputs: norm 0.370 (median); codebook +-1/512: norm about 0.0045" in text
    assert "N(0, 1) codebook: test error 0.0892; codes used 1 of 512; perplexity 1.0" in text


@pytest.mark.reference
def test_problem_script():
    text = run("budget.py")
    for (fix, k), (error, used, perplexity, bits) in ROWS.items():
        assert f"{k:6d}  {fix:6s}  {error:10.4f}  {used:4d}  {perplexity:10.1f}  {bits:8d}" in text
