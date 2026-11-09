"""Every number in chapter 2's solutions, recomputed. The reference tests load the cached base model."""
import subprocess
import sys
from pathlib import Path

import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"
a, b = 1.5, 0.035


def test_exercises_1_and_2():
    assert (16 * 16 + 120) * 4 == 1_504 and (16 * 100 + 4_950) * 4 == 26_200 and 115 * 4 == 460
    assert 2 * 2 * 64 * 64 * 4 == 65_536 and 2 * 32 * 4096 * 2 == 524_288


def test_exercise_6():
    assert sum(a + b * c for c in range(16, 116)) == pytest.approx(379.25)
    cached = a + 16 * b + 99 * a
    assert cached == pytest.approx(150.56) and round(379.25 / cached, 1) == 2.5
    assert a + b * 128 == pytest.approx(5.98) and round(5.98 / a, 1) == 4.0


def test_exercise_8():
    rows = {k: (a + (a + b * k) / (128 - k), (k + 127) / 2) for k in (32, 64, 96, 120)}
    want = {32: (1.527, 79.5), 64: (1.558, 95.5), 96: (1.652, 111.5), 120: (2.2125, 123.5)}
    assert all(rows[k][0] == pytest.approx(want[k][0], abs=5e-4) and rows[k][1] == want[k][1] for k in want)
    assert round(a + (a + b * 100) / 28, 2) == 1.68


def test_problem():
    saved = lambda P, n: b * ((n - 1) * P + n * (n - 1) / 2)  # noqa: E731
    assert saved(16, 100) == pytest.approx(228.69) and saved(100, 28) == pytest.approx(107.73)
    assert 4096 * 115 == 471_040 and 4096 * 127 == 520_192
    byte_s = 4096 * 0.0015 * (99 * 16 + 4950)
    assert round(byte_s) == 40_145
    assert round(byte_s / 0.15056) == 266_637 and round(2**28 / 266_637) == 1_007
    assert f"{b / (4096 * a):.1e}" == "5.7e-06" and round((0.015 + b * 128) / 0.015) == 300
    per_token, flat = 2 * 80 * 8 * 128 * 2, 2 * 80 * 64 * 128 * 2
    assert (per_token, flat) == (327_680, 2_621_440)
    assert (int(80e9 // per_token), int(80e9 // flat)) == (244_140, 30_517)
    assert (int(80e9 // per_token // 8192), int(80e9 // flat // 8192)) == (29, 3)
    assert round(29 * 8192 * per_token / 3e12 * 1000) == 26 and round(1.4e11 / 3e12 * 1000) == 47


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex4_one_too_large.py", "at cache position 127: IndexError: index out of range in self\n"
                             "largest logit difference before that: 4.07"),
    ("ex7_position_loss.py", "positions 112 to 123: 2.3899\npositions 124 to 127: 2.5164"),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True).stdout
    assert printed in out
