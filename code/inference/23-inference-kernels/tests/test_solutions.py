"""Every number in chapter 23's solutions, recomputed or checked against the exercise scripts' output. Exercises 4
and 7 are measured and checked for their structure and for the claims the solutions make of them; exercise 5 and the
problem read the captured outputs, so they are checked against those."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/23-inference-kernels.tex").read_text(encoding="utf8").split())
needs_gcc = pytest.mark.skipif(not shutil.which("g++"), reason="no g++")
BASE = ROOT / ".lab-cache" / "engine" / "base.oaiw"
needs_base = pytest.mark.skipif(not BASE.exists(), reason="chapter 8 has not exported BASE")


def run(script):
    cmd = ["bash", script] if script.endswith(".sh") else [sys.executable, script]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=EXERCISES, check=True, timeout=600).stdout


def test_arithmetic():
    assert 2 * 4096 * 128 * 4 == 4_194_304 and "about 4.2 million" in SOL
    assert 920_576 - 66_560 == 854_016 and "0.85 million" in SOL
    assert round(4 * 9.9 / 18.6, 1) == 2.1 and round(9.9 / 18.6, 1) == 0.5


def test_exact_exercises():
    out = run("ex1_counts.py")
    assert "one token                    920,576" in out and "28.5%" in out and "21.4%" in out and "7.2%" in out
    assert "920\\,576 multiply-adds" in SOL
    out = run("ex2_bound.py")
    assert "bound 4.16e-03, error 1.59e-05" in out and "518 additions a term, bound 5.27e-04, error 5.10e-06" in out
    assert "bound 2.74e-04, error 1.28e-06" in out and "bound 1.28e-04, error 6.23e-07" in out
    out = run("ex3_stride.py")
    assert "stride 16,384 bytes, 32,768 cache lines, 4,096 pages" in out and "stride    512 bytes" in out
    assert "512 pages for one head" in out


@needs_gcc
def test_exercise_6_nan():
    lines = run("ex6_nan.sh").splitlines()
    assert lines[0].endswith("NaN found") and lines[1].endswith("NaN found") and lines[2].endswith("all finite")


@pytest.mark.reference
@needs_gcc
@needs_base
def test_exercise_8_margins():
    out = run("ex8_margins.py")
    assert out == "14400 positions, 49 at risk in 35 prompts, 2 where the greedy token flips\n"
    assert "14\\,400 generated positions; at 49 of them, in 35 prompts" in SOL


def test_read_from_outputs():
    out = run("ex5_intensity.py")
    rate, bandwidth = (float(x) for x in (out.split()[2], out.split()[8]))
    assert f"about {rate:.1f} multiply-adds a nanosecond" in SOL and f"about {bandwidth:.1f}\\,GB/s" in SOL
    assert "arithmetic binds from B = 2.1" in out and "arithmetic binds from B = 0.5" in out
    out = run("pb_report.py")
    for printed, written in (("89.1% of a token", "about 89\\,\\%"), ("x4.6", "about 4.6 times"),
                             ("x4.5, no flag", "about 4.5 times"), ("x2.3", "about 2.3 times"),
                             ("x2.6 at 8", "about 2.6 times"), ("x2.2 on 4", "about 2.2 times")):
        assert printed in out and written in SOL, printed


@pytest.mark.reference
@needs_gcc
def test_measured_exercises_structure():
    lines = run("ex4_gelu_cost.py").splitlines()
    assert len(lines) == 2
    for line in lines:
        erf, tanh = (float(line.split(name)[1].split()[0]) for name in (" erf ", " tanh "))
        assert erf < tanh  # the claim the solution makes: the approximation is the slower one
    assert float(lines[1].split(" erf ")[1].split()[0]) < 1.5
    out = run("ex7_transposed.py")
    head, transposed = (float(out.split(name)[1].split()[0]) for name in ("head-major ", "transposed "))
    assert transposed < head and out.strip().endswith("4.5e-08")
