"""Every number in chapter 2's solutions, checked against the exercise scripts' output. Scripts on the hand-typed
tables are exact everywhere; those that fit scikit-learn models are exact on this machine (reference)."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=600).stdout


def test_tables():
    out = run("ex2_halving.py")
    assert "2010-2014: halves every 1.89" in out and "2014-2017: halves every 2.02" in out and "2010-2017: halves every 1.73" in out
    out = run("ex4_outside.py")
    assert "difference 1.11 points" in out and "difference 0.55 points" in out and "outside data allowed 15.32%" in out
    out = run("ex5_ci.py")
    assert "16.04% to 16.81%, printed 16.04% to 16.80%" in out and "25.71% to 26.63%, printed 25.71% to 26.65%" in out
    out = run("ex6_fixed_percentage.py")
    assert "geometric mean x0.697 a year, 30.3% less" in out and "without 2012: geometric mean x0.707" in out
    assert "range x0.54 to x0.91" in out
    out = run("ex7_human.py")
    assert "95% interval 3.99% to 6.21%" in out and "2015: 3.57% below" in out and "2014: 6.66% above" in out
    out = run("ex8_asymptote.py")
    assert "no floor: squared log error 0.1472, yearly factor 0.670" in out
    assert "floor 0.20%: squared log error 0.1463, yearly factor 0.662" in out
    for s in ("from 3.99\\,\\% to 6.21\\,\\%", "0.1463 and 0.662", "$\\times0.697$", "1.89 years on 2010--2014"):
        assert s in SOL, s


def test_problem():
    out = run("pb_benchmark.py")
    for s in ("2012: gap  9.75 points, 37.3%", "2010: gap  5.46 points", "2011: gap  5.24 points", "2015: gap  0.01 points",
              "winner fell 9.35 points, 36.3%", "gap = 53.6 standard errors", "gap = 0.2 standard errors",
              "of the gap 0.182", "standard errors 0.117 and 0.139", "standard errors 0.059 and 0.059 points, of the gap 0.083",
              "n = 14,406", "n = 6,915", "n = 2,236", "1.96 standard errors 1.57 points", "halving time 1.73 years",
              "fell x7.3"):
        assert s in out, s
    for s in ("53.6 standard errors", "14\\,406 images", "6\\,915 images", "2\\,236 images", "1.57 points", "A factor of 7.3"):
        assert s in SOL, s


@pytest.mark.reference
def test_model_exercises():
    out = run("ex1_crossover.py")
    assert out.count("ahead from n = 17") == 3 and "n = 38" in out and "n = 21" in out
    assert "prototypes 75.0%" in out and "prototypes 60.2%" in out
    out = run("ex3_chance.py")
    assert "1000 classes: uniform guess top-1 error 99.9%, top-5 99.5%" in out and "top-5 error 0.13%" in out
    for s in ("from 60.2\\,\\% to 75.0\\,\\%", "99.9\\,\\% and 99.5\\,\\%"):
        assert s in SOL, s
