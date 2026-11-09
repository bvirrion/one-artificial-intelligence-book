"""Every number in chapter 20's solutions, recomputed or checked against the exercise scripts' output; every
exercise is exact."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/20-long-sessions-and-tool-loops.tex").read_text(
    encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


def test_arithmetic():
    assert round(3000 / 865, 1) == 3.5 and "about 3.5 here" in SOL
    S, c, s = 3000, 32_000, 2000
    assert round((5 * s + 1.25 * s + 0.1 * S) / (0.1 * (c - S - s)), 1) == 4.7
    assert 3000 + 865 * 11 - 865 - 5000 == 6650 and "about 6\\,700 tokens" in SOL
    assert 24_879 - 3_682 == 21_197 and round(0.060 / 0.368, 2) == 0.16 and round(0.1128 / 0.368, 2) == 0.31


@pytest.mark.reference
def test_exercises_1_to_4_reference():
    out = run("ex1_ratio.py")
    assert "median output 240 tokens:  19163 turns, input:output   71:1" in out and "  40:1" in out
    assert "   80         2,973,400     71,335    41.7" in run("ex2_growth.py")
    out = run("ex3_ttl.py")
    assert "TTL    30 s: misses  1935, input bill  25.0%" in out and "TTL  3600 s: misses     0, input bill  15.4%" in out
    out = run("ex4_warm_limit.py")
    assert "at most  0 refreshes: input bill 18.75%, misses  690" in out
    assert "at most 12 refreshes: input bill 16.05%, misses    0" in out


@pytest.mark.reference
def test_exercises_5_to_8_reference():
    out = run("ex5_compaction.py")
    assert "summary   500, output at  3.0: best limit  8,000, bill  11.7%" in out
    assert "summary  8000, output at 10.0: best limit  never, bill  18.7%" in out
    out = run("ex6_position.py")
    assert "after the system prompt     : input bill 106.2%" in out and "5,000 tokens before the end : input bill  43.0%" in out
    out = run("ex7_chunk.py")
    assert "cold  20%,   128: chat ITL p50  16.3 ms, max     22 ms; cold resume TTFT p50 140.43 s" in out
    assert "cold   5%,  4096: chat ITL p50  11.2 ms, max    178 ms" in out
    out = run("ex8_affinity.py")
    assert "routed by session: 85.3%" in out and "routed at random: 43.3%" in out


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_fortieth.py")
    assert "a session without a cache $2.488, with one $0.368" in out
    assert "$0.1128 uncached, $0.0143 cached" in out
    assert "one miss at turn 36: $0.473" in out and "compact at turn 21: $0.319" in out
    assert "1,000,000 sessions a day: $2,487,900 uncached, $368,160 cached" in out
