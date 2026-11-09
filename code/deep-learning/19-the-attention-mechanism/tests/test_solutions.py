"""Every numerical answer in the solutions file, recomputed."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "19-the-attention-mechanism"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def test_exercise_1_counts():
    text = run("counts.py")
    d, T = 512, 1024
    assert 4 * d * d + 4 * d == 1_050_624 and "parameters   1050624 (lab 1050624, torch 1050624)" in text
    assert f"maps {4 * T * d * d:.2e}, scores {T * T * d:.2e}, weighted sum {T * T * d:.2e}" in text
    assert f"{4 * T * d * d:.2e}" == "1.07e+09" and f"{T * T * d:.2e}" == "5.37e+08"
    assert 2 * T * T * d == 4 * T * d * d  # the crossing T = 2d
    assert "1\\,050\\,624" in SOL and "$1.07\\times10^{9}$" in SOL and "$5.37\\times10^{8}$" in SOL
    assert "that is $T = 2d$, 1\\,024 tokens here" in SOL


def test_exercise_2_soft_gradient():
    text = run("soft_grad.py")
    assert "scale    1: answer 13.823, autograd [-3.1125, -0.5822], formula [-3.1125, -0.5822]" in text
    assert "scale    4: answer 10.026, autograd [-0.1041, 0.0932], formula [-0.1041, 0.0932]" in text
    assert "scale   16: answer 10.000" in text
    assert "$(-3.1125, -0.5822)$ at $c = 1$" in SOL and "$(-0.1041, 0.0932)$ at 4" in SOL
    # at scale 16 the second key's weight: scores 32 against 8
    assert math.exp(8 - 32) < 1e-10


def test_exercise_3_masks():
    text = run("masks.py")
    assert "lab and F.scaled_dot_product_attention, same mask: 1.8e-07" in text
    assert "the same call with the mask inverted: 1.8e+00" in text
    assert "nn.MultiheadAttention with True = padding against True = real: 1.0e+00" in text
    assert "every key masked: weights [nan, nan, nan, nan, nan]" in text
    assert "differ by 1.8 for" in SOL and "and by 1.0 for" in SOL


def test_exercise_6_temperature():
    text = run("temperature.py")
    for size, largest, grad in ((1, "0.116", "1.4e+00"), (4, "0.628", "2.9e+00"), (16, "0.999", "1.5e-02"),
                                (64, "1.000", "8.7e-13"), (256, "1.000", "0.0e+00")):
        assert f"|query| {size:4d}: largest weight {largest}, |gradient| {grad}" in text
    assert round(1 / 32, 3) == 0.031
    assert "largest 0.116 against $1/32 = 0.031$" in SOL and "$1.5\\times10^{-2}$" in SOL
    assert "$8.7\\times10^{-13}$" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_7_cross_permutations():
    text = run("cross_perm.py")
    assert "queries shuffled, against the outputs shuffled: 0.0e+00" in text
    assert "key-value pairs shuffled together, against the outputs: 7.5e-08" in text
    assert "keys shuffled alone, against the outputs: 2.1e+00" in text
    assert "prints 0, $7.5\\times10^{-8}$ (rounding: the sum runs in another order) and 2.1" in SOL


def test_exercise_8_jacobian():
    text = run("jacobian.py")
    assert "score sd    1: largest weight 0.5926, Jacobian gap 0.0e+00, spectral norm 3.50e-01" in text
    assert "score sd    4: largest weight 0.7934, Jacobian gap 3.0e-08, spectral norm 2.59e-01" in text
    assert "score sd   16: largest weight 1.0000, Jacobian gap 8.0e-11, spectral norm 1.77e-05" in text
    assert max(2 * a * (1 - a) for a in (i / 1000 for i in range(1001))) == 0.5
    assert "spectral norms 0.35, 0.26 and $1.8\\times10^{-5}$" in SOL and "0.59, 0.79 and 1.0000" in SOL


@pytest.mark.reference
def test_exercise_4_copy():
    text = run("copy_task.py")
    for line in ("no attention, reverse, length 16: sequences 0.001, symbols 0.515",
                 "no attention, copy   , length 16: sequences 0.001, symbols 0.323",
                 "attention   , reverse, length 16: sequences 0.950, symbols 0.986",
                 "attention   , copy   , length 16: sequences 0.947, symbols 0.982"):
        assert line in text
    assert "32.3\\,\\% of the symbols right against 51.5\\,\\%" in SOL
    assert "94.7\\,\\% of the sequences right when copying and 95.0\\,\\%" in SOL


@pytest.mark.reference
def test_exercise_5_longer():
    text = run("longer.py")
    rows = {8: ("0.451", "0.993"), 12: ("0.458", "0.970"), 16: ("0.947", "0.996"), 20: ("0.069", "0.731"),
            24: ("0.000", "0.475"), 32: ("0.000", "0.326")}
    for length, (whole, first) in rows.items():
        line = next(x for x in text.splitlines() if x.startswith(f"length {length:2d}:"))
        assert f"sequences {whole}," in line and line.endswith(f"first half of the output {first}")
    assert "94.7\\,\\% of the sequences at 16, but 45.1\\,\\% at 8, 45.8\\,\\% at 12, 6.9\\,\\% at 20" in SOL
    assert "(99.3\\,\\% and 97.0\\,\\% of its symbols)" in SOL and "(73.1, 47.5 and 32.6\\,\\%)" in SOL


@pytest.mark.reference
def test_weekend_problem_budget():
    text = run("budget.py")
    ms = {}
    for line in text.splitlines():
        head, rest = line.split(": multiply-adds ")
        T, d, h = (int(part.split()[1]) for part in head.split(", "))
        flops, weights, timing = rest.split(", ")
        assert flops == f"{2 * T * T * d:.2e}" and float(weights.split()[1]) == round(h * T * T * 4 / 2**20)
        ms[(T, d, h)] = float(timing.split()[0])
    assert ms[(1024, 64, 16)] > 4 * ms[(1024, 64, 1)]  # time follows the weights, not the multiply-adds
    assert ms[(2048, 64, 1)] > 3 * ms[(1024, 64, 1)]
    assert 32 * 4096**2 * 4 / 2**30 == 2 and 24 * 8 * 2 == 384
    assert "a factor of 4.7" in SOL and round(35.5 / 7.5, 1) == 4.7 and round(91.1 / 7.5) == 12
