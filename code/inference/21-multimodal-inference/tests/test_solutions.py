"""Every number in chapter 21's solutions, recomputed or checked against the exercise scripts' output; every
exercise is exact except exercise 7, which is measured and checked for its structure only."""
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/21-multimodal-inference.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


def test_arithmetic():
    assert math.ceil(1568 / 28) * math.ceil(882 / 28) == 1792 and round(1 - 1560 / 2691, 2) == 0.42
    assert round(1456 / 1920, 2) == 0.76 and "factor of 0.76" in SOL
    assert [round(s * 9 * math.exp(0.02) / 20, 2) for s in (0.5, 1.0, 1.5, 2.0)] == [0.23, 0.46, 0.69, 0.92]
    assert round((2.0 * 9 * math.exp(0.02) + 1.5) / 20, 2) == 0.99
    assert round(3.0 * 9 * math.exp(0.02) / 20, 2) == 1.38 and round((4 + 30) * math.exp(0.02) / 40, 2) == 0.87
    assert (4 + 15) / 2 == 9.5 and round(1 - 9.5 / 13.5, 2) == 0.30
    assert round((9 * math.exp(0.02) + 0.1 * 50) / 20, 2) == 0.71 and "about 0.71" in SOL


def test_exercises_1_to_4():
    out = run("ex1_screenshot.py")
    assert "standard 1456 x 819: 1,560" in out and "high-resolution 2576 x 1449: 4,784" in out
    assert "as sent 10,764" in out and "1000 x 1000: 1,296" in out
    out = run("ex2_formulas.py")
    assert "768 x 3000: 28-pixel patches 3,024, 512-pixel tiles 1,445" in out and "tiles 1,105" in out
    assert "a 30 s window at a 10 ms stride: 3,000 frames" in run("ex3_frames.py")
    out = run("ex4_skew.py")
    assert "skew 0.6: 1,992 distinct images" in out and "  1.8%  13.6%  42.3%" in out
    assert "skew 1.6:   556 distinct images" in out and " 73.9%  93.7%  97.2%" in out


def test_exercises_5_6_8_and_problem():
    out = run("ex5_pool_size.py")
    assert "1 encoders, limit 10: refused 113, TTFT p99  1.00 s" in out
    assert "2 encoders, limit None: refused   0, TTFT p99  0.47 s, max  0.54 s" in out and "p99  0.17 s" in out
    out = run("ex6_buffer.py")
    assert "1,346    334      7    0; under 0.1 % from 4 frames (80 ms)" in out
    assert "from 6 frames (120 ms)" in out and "13,256  6,193  2,040  281; under 0.1 % not up" in out
    out = run("ex8_ahead.py")
    assert " 8 frames ahead: missed     1 of 30,000; a barge-in wastes 13 frames" in out and "0.36 s" in out
    assert "25 frames ahead: missed     0 of 30,000; a barge-in wastes 30 frames, heard over the user for 0.70 s" in out
    out = run("pb_budget.py")
    for line in ("0.5    2.07%    2.43%   27.85%", "2.0    5.02%    1.11%   68.68%", "1.5    0.01%    0.08%    5.49%",
                 "2.0    0.36%    0.16%   18.90%"):
        assert line in out
    assert "0.92 before stalls" in out


def test_exercise_7_structure():  # measured: the frame counts, never the times
    out = run("ex7_frame_size.py").splitlines()
    assert [line.split(":")[0] for line in out] == ["frames of 10 ms", "frames of 20 ms", "frames of 40 ms"]
    assert [line.split(" of ")[-1].split(",")[0] for line in out] == ["1000", "500", "250"]
