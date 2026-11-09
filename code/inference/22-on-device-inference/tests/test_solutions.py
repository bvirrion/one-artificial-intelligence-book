"""Every number in chapter 22's solutions, recomputed or checked against the exercise scripts' output. Exercises 5
and 6 read the width-512 file that step 2 writes; exercise 5 is measured and checked for its structure only."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/22-on-device-inference.tex").read_text(encoding="utf8").split())
WIDE = ROOT / ".lab-cache" / "engine" / "inf22-width512.oaiw"
needs_wide = pytest.mark.skipif(not WIDE.exists(), reason="step 2 has not written the width-512 file")


def run(script):
    return subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, cwd=EXERCISES,
                          check=True).stdout


def test_arithmetic():
    assert round(0.72 + 0.3, 2) == 1.02 and "about 1.02\\,MiB" in SOL
    assert round((171_264 + 942_848) / 2) == 557_056 and round(557_056 / 1024) == 544
    assert round(20 / 14.38 - 1, 2) == 0.39 and round(6389 / 3814, 1) == 1.7
    assert round(52_834_368 / 10.5e-3 / 1e9, 1) == 5.0 and round(0.4764 / 0.0947) == 5
    assert round(4 - 3.12 - 0.5, 2) == 0.38 and round(6 - 3.12 - 0.5, 2) == 2.38


def test_exact_exercises():
    out = run("ex1_budget.py")
    assert "SMALL, 32-bit, 64        weights   0.65 MiB, keys and values  0.06 MiB, total   0.72 MiB" in out
    assert "1B, 4-bit, 8,192         weights   0.47 GiB, keys and values  1.00 GiB, total   1.47 GiB" in out
    out = run("ex2_alignment.py")
    assert "aligned to 4: 0, to 32: 0, to 64: 0" in out and "aligned to 4: 53, to 32: 53, to 64: 0" in out
    out = run("ex3_context.py")
    assert "4 GiB, 3-bit weights, runtime 1.0 GiB: 32 heads 16-bit   1,351, 8 heads 8-bit  10,814" in out
    out = run("ex7_throttle.py")
    assert "first   600 s: mean 14.38" in out and "first  1800 s: mean 12.80" in out
    out = run("ex8_kv_vs_weights.py")
    assert "6,389, a quarter of the heads 16-bit  25,558, 8-bit  51,116" in out
    out = run("pb_fit.py")
    assert "7B   8-bit  7.52 GiB   6.6/s no   4-bit  4.26 GiB  12.4/s no   3-bit  3.44 GiB  15.8/s yes" in out
    assert "3B   8-bit  3.62 GiB   7.5/s no   4-bit  2.23 GiB  13.5/s no   3-bit  1.88 GiB  16.9/s yes" in out
    assert "5.0 GB/s" in out


@pytest.mark.reference
def test_exercise_4_reference():
    out = run("ex4_budgets.py")
    assert "from   180 KiB: small at 8 bits" in out and "from   500 KiB: base at 4 bits" in out
    assert "base at 3 bits" not in out


@needs_wide
def test_exercises_5_and_6_structure():
    lines = run("ex5_willneed.py").splitlines()
    assert [line.split(":")[0] for line in lines] == ["cold, no advice", "cold, WILLNEED", "warm, no advice"]
    out = run("ex6_rss.py")
    assert "map : after loading anon   +0.0 file   +0.0" in out and "read: after loading anon  +50.4" in out
