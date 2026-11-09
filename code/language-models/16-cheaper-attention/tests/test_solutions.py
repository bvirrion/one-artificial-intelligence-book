"""Every numerical answer in the solutions file, recomputed. Scripts that train or read the cached runs are `reference`."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOLUTIONS = " ".join((ROOT / "parts/language-models/solutions/16-cheaper-attention.tex")
                     .read_text(encoding="utf8").split())
SOLUTIONS = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOLUTIONS)  # term links off
sys.path.insert(0, str(HERE / "exercises"))
from cache_sizes import attention_parameters, cache_bytes  # noqa: E402


def script(name):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          env=env).stdout


def test_cache_sizes():
    assert cache_bytes(18, 1, 256) == 18_432 and cache_bytes(18, 1, 256, 8192) == 144 * 2**20
    assert cache_bytes(28, 16, 256) == 458_752 == 448 * 2**10 and cache_bytes(28, 16, 256, 8192) == 3.5 * 2**30
    assert cache_bytes(32, 8, 128) == 128 * 2**10 and cache_bytes(32, 8, 128, 8192) == 2**30
    assert cache_bytes(28, 16, 256) / cache_bytes(32, 8, 128) == 3.5
    assert round(cache_bytes(32, 8, 128) / cache_bytes(18, 1, 256)) == 7
    assert cache_bytes(4, 4, 32, bytes_per_number=4) == 4_096
    for number in ("18\\,432", "458\\,752", "3.5~GiB", "144~MiB"):
        assert number in SOLUTIONS, number


def test_reach_answers():
    assert min(w for w in range(2, 64) if 2 * (w - 1) >= 63) == 33
    assert min(n for n in range(1, 64) if 3 * n >= 63) == 21
    assert 32 * 4095 == 131_040 and 32 * 4096 == 131_072


def test_parameter_answers():
    assert [attention_parameters(64, 8, g) for g in (1, 2, 4, 8)] == [9_216, 10_240, 12_288, 16_384]
    counts = [attention_parameters(512, 8, g) for g in (8, 2, 1)]
    assert counts == [1_048_576, 655_360, 589_824]
    assert round(100 * (1 - counts[2] / counts[0])) == 44 and 1 - 1 / 8 == 0.875


def test_server_answers():
    free = 80 - 14
    per_context = {kv: cache_bytes(32, kv, 128, 8192) / 2**30 for kv in (32, 8, 1)}
    assert per_context == {32: 4, 8: 1, 1: 0.125}
    assert [int(free // c) for c in per_context.values()] == [16, 66, 528]
    assert [int(free // (4 * c)) for c in per_context.values()] == [4, 16, 132]
    windowed = [cache_bytes(32, kv, 128, 4096) / 2**30 for kv in (32, 8, 1)]
    assert windowed == [2, 0.5, 0.0625] and [int(free // c) for c in windowed] == [33, 132, 1056]
    assert cache_bytes(32, 8, 128, 32768) / cache_bytes(32, 8, 128, 4096) == 8
    for number in ("16, 66 and 528", "4, 16 and 132", "33, 132 and 1\\,056"):
        assert number in SOLUTIONS, number


def test_rolling_answer():
    out = script("rolling.py")
    gaps = [float(line.split()[-1]) for line in out.splitlines()]
    assert len(gaps) == 4 and max(gaps) <= 2.4e-7


def test_derived_differences():
    assert round(3.340 - 3.204, 3) == 0.136 and round(2.875 - 2.798, 3) == 0.077
    assert round(3.172 - 3.104, 3) == 0.068 and round(3.336 - 3.172, 3) == 0.164 and round(3.204 - 3.104, 3) == 0.100
    assert round(1.439 - 1.424, 3) == 0.015 and round(1.427 - 1.424, 3) == 0.003
    assert round(0.28 / 1.51, 2) == 0.19


@pytest.mark.reference
def test_paired_answer():
    out = script("paired.py")
    for line in ("2 groups   +0.0135  +0.0115  +0.0159  +0.0131        0.0020      0.0013",
                 "1 group    +0.0228  +0.0260  +0.0283  +0.0143        0.0053      0.0043",
                 "window 4   -0.1320  -0.1357  -0.1313  -0.1290        0.0020      0.0020",
                 "window 8   +0.0001  -0.0339  +0.0042  +0.0301        0.0172      0.0186",
                 "window 16  +0.0071  +0.0074  -0.0099  +0.0239        0.0103      0.0098"):
        assert line in out, line


@pytest.mark.reference
def test_long_and_rotary_answers():
    out = script("window_long.py")
    assert "     4                         3.204                         2.798" in out
    assert "  full                         3.340                         2.875" in out
    out = script("rope_window.py")
    for line in ("rotary         4   3.101  3.107  3.106   3.104", "rotary      full   3.177  3.182  3.157   3.172"):
        assert line in out, line


@pytest.mark.reference
def test_uptrain_answer():
    out = script("uptrain.py")
    assert "   1    3.340                3.880       3.647        3.456        3.343         3.309            3.366" in out
    assert "   2    3.334                3.822       3.567        3.430        3.339         3.301            3.363" in out


@pytest.mark.reference
def test_deeper_copy_answer():
    rows = {int(line.split()[0]): line.split()[2:] for line in script("deeper_copy.py").splitlines()[1:]}
    assert rows[7] == ["1.00", "0.98"]
    assert all(float(a) < 0.1 and float(b) < 0.1 for k, (a, b) in rows.items() if k > 7)
