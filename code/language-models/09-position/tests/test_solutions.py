"""Every numerical answer in the solutions file, recomputed."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "outputs"


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True).stdout


def test_wavelengths_and_turns():
    waves = [2 * math.pi * 10000 ** (2 * i / 64) for i in range(32)]
    assert [round(w, 1) for w in waves[:7]] == [6.3, 8.4, 11.2, 14.9, 19.9, 26.5, 35.3]
    assert round(waves[-1], -3) == 47_000
    assert sum(w <= 32 for w in waves) == 6 and sum(w <= 64 for w in waves) == 9


def test_problem_counts():
    rope_pairs = [i for i in range(16) if 31 * 10000 ** (-2 * i / 32) < 2 * math.pi]
    sinusoid_pairs = [i for i in range(32) if 31 * 10000 ** (-2 * i / 64) < 2 * math.pi]
    assert rope_pairs[0] == 3 and len(rope_pairs) == 13 and sinusoid_pairs[0] == 6 and len(sinusoid_pairs) == 26
    assert round(2 * math.pi / 31, 3) == 0.203
    assert round(100 * 2048 / 117_440, 1) == 1.7 and 1024 * 768 == 786_432 and 1024 * 768 * 4 == 3_145_728
    assert 2 * 64 * 2 == 256 and 3 * 64 * 64 == 12_288 and round(100 * 256 / 12_288) == 2


def test_problem_table_from_outputs():
    past = {line[:9].strip(): float(line[9:].split()[2])
            for line in (OUT / "s13_table.txt").read_text(encoding="utf8").splitlines()[2:]}
    rows = {}
    for line in (OUT / "s12_extend.txt").read_text(encoding="utf8").splitlines()[2:]:
        name, values = line[:9].strip(), [float(v) for v in line[9:].split()]
        assert abs(sum(values[4:]) / 4 - past[name]) < 0.006
        rows[name] = (values[3], round(past[name], 2))
    assert rows == {"none": (3.57, 3.61), "learned": (3.15, 4.47), "sinusoid": (3.20, 5.34), "rope": (3.13, 4.02),
                    "rope, v": (3.13, 3.36)}
    changes = {k: round(past[k] - a, 2) for k, (a, _) in rows.items()}
    assert changes == {"none": 0.04, "learned": 1.32, "sinusoid": 2.14, "rope": 0.89, "rope, v": 0.23}


def test_table_gaps_quoted_in_the_text():
    table = {}
    for line in (OUT / "s13_table.txt").read_text(encoding="utf8").splitlines()[2:]:
        table[line[:9].strip()] = [float(v) for v in line[9:].split()]
    prose = {k: (v[0] + v[1]) / 2 for k, v in table.items()}
    past = {k: (v[2] + v[3]) / 2 for k, v in table.items()}
    assert round(past["rope"] - prose["rope"], 1) == 0.9 and round(past["learned"] - prose["learned"], 1) == 1.5
    assert round(past["sinusoid"] - prose["sinusoid"], 1) == 2.4
    assert round(table["none"][0] - table["learned"][0], 2) == 0.32
    assert max(abs(v[0] - v[1]) for v in table.values()) <= 0.021
    assert round(max(abs(v[2] - v[3]) for v in table.values()), 2) == 0.31


@pytest.mark.reference
def test_exercise_scripts():
    assert "best loss of a bag: 2.113 over 580000 predictions" in script("bag_bound.py")
    out = script("sinusoid_shift.py")
    assert "k =  1: largest error over 63 positions 1.1e-06" in out and "k = 20: largest error over 44 positions 9.4e-07" in out
    assert "cache against full pass: 3.7e-08" in script("kv_cache.py")
    out = script("copy_distance.py")
    assert "k =  1: learned 35 steps, rope 40 steps" in out and "k = 28: learned 60 steps, rope 105 steps" in out
    out = script("interpolate.py")
    assert "halved         3.48  3.41  3.39  3.46  3.37  3.38  3.39  3.37" in out
    out = script("position_probe.py")
    for line in ("N = 1, untrained: mean error 7.87", "N = 1, trained:   mean error 8.05", "N = 2, trained:   mean error 7.81",
                 "guessing the middle every time: 8.00"):
        assert line in out
