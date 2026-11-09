"""Every number in chapter 26's solutions, checked against the exercise scripts' output. Exercises 2 to 7 are
exact: counts and the simulator. Exercise 1 and Parts I and II of the problem read the saved measured runs, and
exercise 8 runs the engines: those are reference tests."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/26-project-compare-two-serving-designs.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=900).stdout


def test_arithmetic():
    assert 8 * -(-875 // 16) == 440 and 2048 - 440 > 1328 and 2048 - 440 < 1685
    assert -(-(1922 + 753) // 16) == 168 and "about 170 blocks" in SOL
    assert round(75.2 - 63.9, 1) == 11.3 and "11.3 requests a second" in SOL
    assert round(19.8 - 14.1, 1) == 5.7 and "by 5.7" in SOL


def test_split_and_capacity():
    out = run("ex2_split.py")
    for line in ("A, round robin     1.01", "B, session mod n   1.05", "B, session hashed  1.39",
                 "A, round robin     1.03", "B, session mod n   1.06", "B, session hashed  1.18"):
        assert line in out, line
    out = run("ex3_capacity.py")
    assert "design A: distinct blocks per engine 1,965 and 1,685" in out
    assert "128: 19%, 256: 33%, 512: 41%, 1024: 46%, 2048: 47%" in out
    assert "design B: distinct blocks per engine 1,328 and 1,259" in out
    assert "128: 28%, 256: 47%, 512: 60%, 1024: 63%, 2048: 63%" in out


def test_fleet_exercises():
    out = run("ex4_think.py")
    assert "think    1 s, 76.5 requests/s: A goodput  63.9/s, cached 29%; B goodput  75.2/s, cached 61%" in out
    assert "think   64 s, 46.4 requests/s: A goodput  46.4/s, cached 36%; B goodput  46.3/s, cached 55%" in out
    out = run("ex6_targets.py")
    assert "TTFT 0.10 s, ITL 20 ms: A  51.5/s, B  68.3/s, B - A +16.8" in out
    assert "TTFT 0.10 s, ITL 40 ms: A  58.3/s, B  69.4/s, B - A +11.1" in out
    assert "TTFT 0.25 s, ITL 40 ms: A  73.6/s, B  73.5/s, B - A  -0.1" in out
    out = run("ex7_reversal.py")
    assert " 2 workers,  4.2 requests/s a worker: A    8.1, B - A   -0.3, bounded - A   +0.2" in out
    assert " 2 workers,  8.6 requests/s a worker: A    1.2, B - A   +0.7, bounded - A   +0.7" in out
    assert "16 workers,  6.8 requests/s a worker: A    9.6, B - A  +19.8, bounded - A  +14.1" in out
    assert "16 workers,  9.0 requests/s a worker: A    6.1, B - A   +4.6, bounded - A   +5.2" in out


def test_coverage():
    out = run("ex5_coverage.py")
    assert " 3 pairs: bootstrap holds it 74.2%, Student's t 94.9%" in out
    assert " 6 pairs: bootstrap holds it 86.0%, Student's t 94.8%" in out
    assert "24 pairs: bootstrap holds it 94.2%, Student's t 95.6%" in out


@pytest.mark.reference
def test_saved_runs():
    out = run("ex1_pairs.py")
    assert "goodput: 6 pairs, mean +0.0%, sd of a pair's difference 0.0%" in out
    assert "compute: 6 pairs, mean -16.3%, sd of a pair's difference 2.2%" in out
    assert "half-width 5%: about 1 pair, 1 minute" in out and "half-width 2%: about 5 pairs, 7 minutes" in out
    assert "half-width 1%: about 20 pairs, 28 minutes" in out
    assert "a mean of $-16.3\\,\\%$ and a standard deviation of 2.2\\,\\%" in SOL
    assert "$\\pm 2$ about 5 pairs, 7 minutes; $\\pm 1$ about 20 pairs, 28 minutes" in SOL
    out = run("pb_decision.py")
    assert "Part I: B - A goodput +0.00/s [+0.00, +0.00] on A's 3.35/s; A against A up to 0.0%" in out
    assert "rate   6: B - A +0.00/s [+0.00, +0.00]" in out and "rate   9: B - A +0.05/s [+0.05, +0.05]" in out
    assert "an interval of 0.00 to 0.00, on A's 3.35" in SOL and "$+0.05$ at 5.7, in each of three pairs" in SOL
    assert "rate  4.0 a worker: A $1.74, B $1.74 a million good tokens, B saves 0%" in out
    assert "rate  8.2 a worker: A $0.95, B $0.84 a million good tokens, B saves 11%" in out
    assert "rate 16.0 a worker: A $10.86, B $5.47 a million good tokens, B saves 50%" in out


@pytest.mark.reference
def test_pinned():  # measured, about five minutes: two engines, three pairs
    out = run("ex8_pinned.py")
    assert "not pinned (s07) floor: goodput 0.0%, ttft50 5.6%, ttft99 4.7%, itl50 3.4%, compute 5.0%" in out
    assert "against 0.0, 5.6, 4.7, 3.4 and 5.0\\,\\% unpinned" in SOL
    # the pinned floors are this run's: their digits are the capture the solution quotes, the format is checked
    assert re.search(r"^pinned +floor: goodput [0-9.]+%, ttft50 [0-9.]+%, ttft99 [0-9.]+%, itl50 [0-9.]+%, "
                     r"compute [0-9.]+%$", out, re.M)
    assert "0.0\\,\\% for goodput, 1.7\\,\\% for the median first token, 20.9\\,\\% for its tail" in SOL
