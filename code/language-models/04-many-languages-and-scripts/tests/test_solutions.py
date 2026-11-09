"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


def test_bytes():
    assert [len(chr(c).encode()) for c in (0x41, 0xE9, 0x915, 0x1F600)] == [1, 2, 3, 4]


def test_factors():
    assert round(484_267 / 202_458, 2) == 2.39 and round(0.993 / 0.511, 2) == 1.94
    assert round(2.39 * 1.94, 2) == 4.64 or round(484_267 / 202_458 * 0.993 / 0.511, 2) == 4.65
    assert round(291_216 / 202_458, 2) == 1.44 and round(0.989 / 0.511, 2) == 1.94
    assert round(236_839 / 202_458, 2) == 1.17 and round(0.619 / 0.511, 2) == 1.21
    assert round(math.log(484_267 / 202_458) / math.log(4.65), 2) == 0.57
    assert round(20_939 / 95_776, 3) == 0.219 and round(0.545 * 38_424 / 95_776, 3) == 0.219
    assert round(480_913 / 103_497, 2) == 4.65


def test_mixes():
    assert round(100 * (209_709 / 207_470 - 1), 2) == 1.08 and round(100 * (211_059 / 207_470 - 1), 2) == 1.73
    assert round(100 * (211_228 / 207_470 - 1), 1) == 1.8
    assert sum((22477, 26762, 24994, 25090, 24956, 24551, 32019, 26621)) == 207_470
    assert round(22410 / 18241, 2) == 1.23


def test_reach():
    assert round(1051 / 230, 2) == 4.57
    assert [round(128 / x) for x in (2.387, 0.833, 0.511, 0.576)] == [54, 154, 250, 222]
    assert round(22477 / 128) == 176 and round(32019 / 128) == 250
    assert round(100 * 32019 / 207470, 1) == 15.4 and round(100 * 22477 / 207470, 1) == 10.8


def test_sizes():
    assert round(3.054 * 0.833 / math.log(2), 2) == 3.67 and round(3.672 * 38_424 / 8000, 2) == 17.64
    assert round(19.63 / 16.74, 2) == 1.17 and round(17.63 / 16.91, 2) == 1.04
    assert round(3.054 / math.log(2), 2) == 4.41 and round(4.171 / math.log(2), 2) == 6.02
    assert round(1.42 * 4.41 / 6.02, 2) == 1.04


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True).stdout


@pytest.mark.reference
def test_scripts():
    assert "of 200 cuts on a character boundary, 60" in script("cut_safe.py")
    out = script("nfc_grows.py")
    assert "1 -> 2 code points" in out and "U+095F in the Hindi text: 0" in out and "1252" in out
    out = script("boost.py")
    assert "all 219790" in out and "Hindi x 3, ar x 2" in out and "fairness 1.19  all 211228" in out
    out = script("unicode_pieces.py")
    assert "fr letters             22006" in out and "hi letters             27285 tokens,  24544" in out
    assert "hi letters and marks   21160" in out and "hi ASCII PIECE         20939" in out


@pytest.mark.reference
def test_seeds():
    out = script("seeds.py")
    lines = [line for line in out.splitlines() if line.startswith("seed")]
    assert len(lines) == 3 and all(line.split("]")[0].endswith("'nl', 'fr'") for line in lines)
