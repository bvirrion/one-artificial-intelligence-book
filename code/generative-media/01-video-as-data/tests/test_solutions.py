"""Every numerical answer in the solutions file, recomputed; the digits of exercise scripts carry the reference mark."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/generative-media/solutions/01-video-as-data.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=300, cwd=HERE / "exercises").stdout


def test_exercise_1_and_3_by_hand():
    ten = 1920 * 1080 * 3 * 30 * 10
    assert ten == 1_866_240_000 and "= 1\\,866\\,240\\,000$" in SOL
    hour_bits = ten * 360 * 8
    assert round(hour_bits / 1e8) == 53_748 and round(hour_bits / 1e8 / 3600, 1) == 14.9
    assert 72 * 24 / 360 == 4.8 and 4 * 360 / 24 == 60 and 12 * 24 / 360 == 0.8
    assert (2 * 10 + 1) ** 2 == 441


def test_problem_by_hand():
    assert 32 * 32 * 3 * 24 == 73_728 and 32 * 32 * 3 * 60 == 184_320
    assert 1280 * 720 * 3 * 30 == 82_944_000 and 82_944_000 * 60 == 4_976_640_000
    n = 8 * 16 * 3 * 256 * 256
    assert n == 25_165_824 and n * 4 == 100_663_296 and round(n * 4 / 2**20) == 96
    assert (1 + 2 / 4) / 3 == 0.5
    assert math.isclose(4 * 5.5 * 0.6, 13.2) and round(26.4 / 1024, 3) == 0.026
    assert 4 * 3072 + 28 * 170 == 17_048 and round(98304 / 17048, 2) == 5.77 and round(3072 / 170, 1) == 18.1
    assert 12288 + 28 * 85 == 14_668 and round(98304 / 14668, 2) == 6.70 and round(12288 / 14668, 2) == 0.84
    assert sum((8 - k) % 8 for k in range(8)) / 8 == 3.5 and round(3.5 / 24, 2) == 0.15
    assert sum(8 - k for k in range(8)) / 8 == 4.5
    assert round(169 / 49, 2) == 3.45 and round(98304 / 6.15) == 15_984 and 28 * (377 - 132) == 6_860
    assert 234 - 132 > 0 and 300 - 234 == 66 and 377 - 300 == 77


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("square_changes.py")
    assert out.count("[32, 32, 32, 32, 32]") == 3
    out = run("search_range.py")
    for line in ("R = 1: motion-compensated 2.25, copy 5.88", "R = 2: motion-compensated 0.58",
                 "R = 3: motion-compensated 0.22"):
        assert line in out
    out = run("gop_sizes.py")
    for g, b in ((2, 51965), (4, 28710), (8, 17069), (16, 11235), (32, 8372)):
        assert f"G = {g:2d}: {b:6d} bytes" in out
    assert 98304 - 51965 == 46_339 and 11235 - 8372 == 2_863
    out = run("half_pixel.py")
    assert "non-zero vectors: 330, of which with a half pixel: 4" in out
    assert "frames 1, 16, 31: 0.60 9.47 23.61" in out and "0.60 9.47 23.29" in out
    out = run("residual_entropy.py")
    assert "frame 0.941, difference 0.224, residual 0.054" in out and "bits per vector: 1.144" in out
    assert "differences: 21313 bits; residuals and vectors: 7394 bits" in out
    assert round(21313 / 7394, 1) == 2.9
    out = run("problem_speed.py")
    for line in ("speed 0.5: 5.92x, mean P-frame 154", "speed 1: 6.18x, mean P-frame 130",
                 "speed 3: 6.15x, mean P-frame 132", "speed 4: 5.21x, mean P-frame 234",
                 "speed 5: 4.75x, mean P-frame 300", "speed 6: 4.30x, mean P-frame 377",
                 "speed 4: 6.14x, mean P-frame 133", "speed 6: 6.08x, mean P-frame 138"):
        assert line in out
    out = run("random_pairs.py")
    assert "0.157 of the pixels change" in out and "y from 17.1 to 26.7" in out


def test_solutions_quote_the_script_digits():
    for text in ("2.25 levels with $R = 1$, 0.58 with $R = 2$ and 0.22", "17\\,069", "8\\,372",
                 "0.60, 9.47 and 23.61", "0.054", "7\\,394", "speed 6, 4.30 and 377", "15.7\\,\\%"):
        assert text in SOL, text
