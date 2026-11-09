"""Every numerical answer in the solutions file, recomputed."""
import csv
import math
import subprocess
import sys
from pathlib import Path

import pytest
from lab.accounting import parameters
from lab.gpt import GPTConfig
from lab.tokenizer import _merge

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
HELD = {256: 1.0, 512: 0.458, 1024: 0.360, 2048: 0.295}


def params(n, d=128, h=4, layers=4, t=128):
    return parameters(GPTConfig(n, d, h, layers, t))["total"]


def test_exercises():
    ids = list(b"abcabcab")
    ids = _merge(ids, (97, 98), 256)
    assert ids == [256, 99, 256, 99, 256]
    ids = _merge(ids, (99, 256), 257)
    assert ids == [256, 257, 257]
    assert [len(c.encode()) for c in ("\u00e9", "\u20ac", "\U0001d11e")] == [2, 3, 4]
    assert (512 - 256) * 8 == 2048
    assert round(3.685 * 0.465 / math.log(2), 2) == 2.47


def test_problem_part_one():
    assert 44 - sum((4, 4, 3, 3, 2, 2, 2, 2, 2, 2)) == 18
    assert _merge([97] * 4, (97, 97), 256) == [256, 256]


def test_problem_part_two():
    rows = {int(r["size"]): r for r in csv.DictReader(open(ROOT / "figdata/language-models/03-tokenisers/curve.csv"))}
    assert [round(1 / HELD[s], 2) for s in (512, 1024, 2048)] == [2.18, 2.78, 3.39]
    assert round(0.360 / 0.458, 3) == 0.786 and round(0.295 / 0.360, 3) == 0.819
    fit = 510_496
    assert round((1 - float(rows[280]["fit"])) / 24 * fit) == 5352
    assert round((float(rows[1792]["fit"]) - float(rows[2048]["fit"])) / 256 * fit, 1) == 21.5
    slopes = [math.log(b / a) for a, b in ((1, 0.458), (0.458, 0.360), (0.360, 0.295))]
    assert [round(s, 3) for s in slopes] == [-0.781, -0.241, -0.199]


def test_problem_part_three():
    assert 1792 * 8 == 14336
    assert 2 * 2048 * 128 == 524_288 and 4 * 524_288 == 2_097_152 and round(2_097_152 / 14336) == 146
    assert [params(n) for n in (512, 1024, 2048)] == [938_752, 1_069_824, 1_331_968]
    assert params(1024) - params(512) == 2 * 512 * 128 and params(2048) - params(1024) == 2 * 1024 * 128
    rise = [round(100 * (params(b) / params(a) - 1), 1) for a, b in ((512, 1024), (1024, 2048))]
    fall = [round(100 * (1 - HELD[b] / HELD[a]), 1) for a, b in ((512, 1024), (1024, 2048))]
    assert rise == [14.0, 24.5] and fall == [21.4, 18.1]
    assert round(rise[0] / fall[0], 2) == 0.65 and round(rise[1] / fall[1], 2) == 1.35


def test_problem_part_four():
    assert [round(128 / HELD[s]) for s in (512, 1024, 2048)] == [279, 356, 434]
    assert round(0.458 * 567_218 / 512) == 507 and round(0.295 * 567_218 / 2048) == 82
    assert [round(1.83 * math.log(2) / HELD[s], 2) for s in (512, 1024, 2048)] == [2.77, 3.52, 4.30]
    assert round(100 * 131_072 / 938_752, 1) == 14.0
    big = params(512, 768, 12, 12, 1024)
    assert big == 86_592_000 and 2 * 512 * 768 == 786_432
    assert round(100 * 786_432 / big, 2) == 0.91 and round(0.91 / 21.4, 2) == 0.04


def test_interview():
    assert round(2.5 * 0.458 / math.log(2), 2) == 1.65 and round(3.5 * 0.295 / math.log(2), 2) == 1.49


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True).stdout


@pytest.mark.reference
def test_reference_scripts():
    out = script("strip_check.py")
    assert "holds on 1407" in out and "1408 paragraphs" in out and "with 262501" in out and "263478" in out
    assert "at character 153" in out and "newlines in the text 2815, in the tidied text 0" in out
    out = script("trailing_space.py")
    assert "leading space:  25983" in out and "trailing space: 26096" in out and "56722" in out
    out = script("longest_match.py")
    assert "by rank         25917" in out and "longest match   25823" in out and "fewest          25715" in out
    assert "195 b'\\xc3'    -> ''" in script("stream_decode.py")
    assert "same merges True" in script("fast_train.py")
