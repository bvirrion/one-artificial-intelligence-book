"""Every number in chapter 19's solutions that does not depend on the machine, recomputed; the reference tests run
the exact exercise scripts and check what they print. Exercises 7 and 8 start the engine and are not run here:
their numbers are measured, quoted in the brief, and checked for structure by test_behaviour.py."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/19-streaming-and-api-design.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


def test_arithmetic():
    assert 50 * 30 == 1500 and 1500 * 8 == 12_000 and "1\\,500 bytes a second, 12\\,kbit/s" in SOL
    assert 13 - 1 == 12 and 12 * 3 + 1 == 37 and "37 bytes in 37 tokens" in SOL
    assert round(409_179 / 1_702) == 240 and "$409\\,179 / 1\\,702 = 240$" in SOL
    assert [round(0.1 * lag / 240 * 100, 2) for lag in (1, 5, 20)] == [0.04, 0.21, 0.83] and "0.04, 0.21 and 0.83" in SOL
    assert 30 * 86400 // 600 == 4320 and "4\\,320 such runs" in SOL
    assert 100 * 2048 == 204_800 and 100 * 6 == 600 and 10 * 2048 == 20_480 and 10 * 6 == 60
    assert 4 * 100 == 400 and "computes 400 tokens" in SOL
    assert 20_000 * 30 == 600_000 and "600\\,KB" in SOL


@pytest.mark.reference
def test_exercises_1_to_3_reference():
    out = run("ex1_overhead.py")
    assert "'\\n\\n'              2           24           30   15.0" in out and "    6.2" in out
    out = run("ex2_parser.py")
    assert "CRLF line ends  -> []" in out and "two data lines  -> ['one\\ntwo']" in out
    out = run("ex3_scripts.py")
    assert "Hindi     13 characters,  37 bytes,  37 tokens; 12 characters split" in out
    assert "French    17 characters,  19 bytes,  15 tokens;  2 characters split" in out
    assert "emoji      6 characters,  12 bytes,  12 tokens;  2 characters split" in out


@pytest.mark.reference
def test_exercises_4_to_6_reference():
    out = run("ex4_holdback.py")
    assert "10 of 600 tokens held back, longest hold 1" in out and "44 of 600 tokens held back, longest hold 2" in out
    assert "0 of 600 tokens held back, longest hold 0" in out
    out = run("ex5_waste.py")
    assert "10% leave: simulated  4.94 %, formula  5.00 %; lag  1:  0.03 %, lag  5:  0.17 %, lag 20:  0.66 %" in out
    assert "30% leave: simulated 15.72 %, formula 15.00 %" in out
    out = run("ex6_store.py")
    assert "864,000 keys,      7.2 GiB of events,     52.7 MiB" in out and "724.2 GiB" in out
    assert "9656.0 GiB of events,   5273.4 MiB" in out


@pytest.mark.reference
def test_problem_reference():
    out = run("pb_polite.py")
    assert "Part I: 1702 requests, 409,179 output tokens in 10 minutes" in out
    assert "10% leave: computed for nobody  4.94 % without cancellation, 0.17 % with; a month: $175 against $6" in out
    assert "20% leave: computed for nobody  9.35 % without cancellation, 0.41 % with; a month: $331 against $14" in out
    assert "30% leave: computed for nobody 15.72 % without cancellation, 0.65 % with; a month: $556 against $23" in out
    assert "delivered 370,908, the tokens computed 372,571 (0.45 % more)" in out
    assert "204,800 tokens/s without cancellation, 600 with" in out and "20,480 tokens/s without cancellation, 60" in out
