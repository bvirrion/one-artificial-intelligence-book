"""Every number in chapter 25's solutions, recomputed or checked against the exercise scripts' output. Exercises 1
and 4 need no model; the others load BASE, which CI does not have, and are reference tests."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / "parts/inference/solutions/25-verifying-correct-inference.tex").read_text(encoding="utf8")
               .split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=900).stdout


def test_arithmetic():
    assert round(1 - 0.95**100, 3) == 0.994 and round(365 * 0.05) == 18
    assert round(2.0**15 / 2**23 * 100, 1) == 0.4 and "at most 0.4\\,\\%" in SOL
    assert round(7.9e-7 / 1.19e-7) == 7 and round(6.7e-7 / 1.19e-7) == 6 and "about six float32 epsilons" in SOL


def test_exercises_without_a_model():
    out = run("ex1_ulp.py")
    assert "near  16.0: neighbours 1.907e-06" in out and "near  14.6: neighbours 9.537e-07" in out
    assert "float16: 9.766e-04" in out and "6.8 spacings" in out and "52 spacings" in out
    out = run("ex4_nights.py")
    assert "363 of 365 (formula 363)" in out and "Holm at 5 %: 14 of 365" in out


@pytest.mark.reference
def test_exercises_on_base():
    out = run("ex2_floors.py")
    assert "BASE     floor 1.3e-05, largest logit 16.03, floor / largest 7.9e-07" in out
    assert "LATENCY  floor 7.2e-07, largest logit  1.06, floor / largest 6.7e-07" in out
    out = run("ex3_padding_positions.py")
    assert "position  7: largest difference 4.8e-06, same top token True" in out
    assert "position  8: largest difference 2.3e+00, same top token False" in out
    assert "position 10: largest difference 3.4e+00, same top token True" in out
    out = run("ex5_long_drift.py")
    assert "0- 127: mean 6.28e-05, largest 1.29e-04" in out and "896-1023: mean 2.19e-05, largest 3.87e-05" in out
    out = run("ex6_top_p.py")
    assert "kept   2 of 512" in out and "kept  79 of 512" in out and "0.0029" in out and "0.0493" in out
    assert ": 474" in out and ": 5,935" in out
    out = run("ex7_shape.py")
    assert "distance 0.03: top to second draws for 90 % power     8,536; simulated power 97 %" in out
    assert "distance 0.01: top to rare   draws for 90 % power    13,481; simulated power 96 %" in out
    assert "top token 0.177, second 0.094, the 100 rarest together 5.74e-07" in out
    out = run("pb_plan.py")
    assert "84,606 draws a side for one prompt;    112,769 for each of 20,     4,510,760" in out
    assert "1,186,774 draws a side for one prompt;  1,574,336 for each of 20,    62,973,440" in out


@pytest.mark.reference
def test_bit_flips():
    out = run("ex8_bit_flips.py")
    assert "fraction, low bits    93 flips: probes over 1e-4   3, a top token changed   0" in out
    assert "exponent              55 flips: probes over 1e-4  53, a top token changed   9, mean loss moved over 0.01   6" in out
    assert "sign                   8 flips: probes over 1e-4   8, a top token changed   1" in out
