"""Every numerical answer in the solutions file, recomputed. Scripts that train or read the cached runs are
`reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOLUTIONS = " ".join((ROOT / "parts/language-models/solutions/17-attention-alternatives.tex")
                     .read_text(encoding="utf8").split())
SOLUTIONS = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOLUTIONS)  # term links off


def script(name):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True,
                          check=True, env=env).stdout


def test_state_against_cache():
    state = 64 * 5120 * 16 * 2
    per_token = 2 * 32 * 8 * 128 * 2
    assert state == 10 * 2**20 and per_token * 8192 == 2**30 and per_token * 131072 == 16 * 2**30
    assert round(per_token * 8192 / state) == 102 and round(per_token * 131072 / state) == 1638
    for number in ("10~MiB", "1~GiB", "16~GiB", "102", "1\\,638"):
        assert number in SOLUTIONS, number


def test_half_lives():
    assert [round(math.log(2) / r, 2) for r in (0.01, 1)] == [69.31, 0.69]
    assert round(math.log(2) / math.exp(-3), 1) == 13.9 and round(math.log(2) / math.exp(1), 2) == 0.25
    assert round(0.5 ** (64 / (math.log(2) / 0.01)), 2) == 0.53 and round(math.exp(-math.exp(-3) * 64), 2) == 0.04


def test_decay_derivative():
    assert [round(a * math.log(a), 4) for a in (0.99, 0.5, 0.01)] == [-0.0099, -0.3466, -0.0461]


def test_problem_counts():
    assert 4 * 4096 * 4096 * 4 == 256 * 2**20 and 4 * 65536**2 * 4 == 64 * 2**30
    assert 2 * 2 * 64 * 1024 * 4 == 1_048_576 and 2 * 64 * 8 * 4 == 4_096 and 2 * 4 * 64 * 4 == 2_048
    assert 2 * 64 * 1024 * 4 + 64 * 8 * 4 == 526_336 and 2 * 64 * 65536 * 4 + 64 * 8 * 4 == 33_556_480
    assert 2 * 2 * 64 * 65536 * 4 == 64 * 2**20 == 67_108_864 and 1_048_576 // 4_096 == 256
    assert 20 * 4 == 80 and 2 * 32 * 8 == 512
    assert round(131.86 / 30.47, 1) == 4.3 and round(12.0 / 2.3) == 5 and round(16.6 / 2.3) == 7


@pytest.mark.reference
def test_quadratic_scan():
    rows = [line.split() for line in script("quadratic_scan.py").splitlines()[1:]]
    assert [int(r[0]) for r in rows] == [16, 64, 256]
    assert all(float(r[1]) < 1e-5 for r in rows)
    assert all(float(r[3]) > float(r[2]) for r in rows)  # the loop wins on a CPU


@pytest.mark.reference
def test_equal_seconds():
    out = script("more_runs.py")
    assert "selective, 1,500 steps: val 3.117" in out and "attention, 1,500 steps: val 3.356" in out
    assert "attention, 7,500 steps: val 2.831" in out
    assert round(3.356 - 3.117, 2) == 0.24 and round(3.117 - 2.831, 2) == 0.29


@pytest.mark.reference
def test_slow_copy():
    out = script("slow_copy.py")
    assert "600 steps            0.33   0.08   0.06" in out and "2,400 steps          1.00   0.85   0.15" in out


@pytest.mark.reference
def test_contamination():
    rows = {line.split()[0]: [float(v) for v in line.split()[1:]] for line in script("contamination.py").splitlines()[1:]}
    assert rows["selective"] == [0.476, 0.233, 0.068, 0.012, 0.005, 0.0, 0.0]
    assert rows["rwkv"] == [0.422, 0.344, 0.253, 0.032, 0.103, 0.007, 0.002]
