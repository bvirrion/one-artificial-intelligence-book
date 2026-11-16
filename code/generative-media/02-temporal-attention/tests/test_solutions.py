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
SOL = " ".join((ROOT / "parts/generative-media/solutions/02-temporal-attention.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)  # term links
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          env=ENV, timeout=600, cwd=HERE / "exercises").stdout


def test_exercises_by_hand():
    assert [4 * d * d + 6 * d for d in (32, 64)] == [4288, 16768]
    assert 140_803 + 3 * 4288 == 153_667 and round(100 * 12_864 / 153_667, 1) == 8.4
    assert math.ceil(640 / 54) == 12 and round(12 * 64 / 76, 1) == 10.1 and round(11 * 64 / 75, 1) == 9.4
    assert math.ceil(10_240 / 1_014) == 11 and round(11 * 1024 / 1035, 1) == 10.9 and round(10_240 / 1034, 1) == 9.9
    residuals = [f * f - 7 * f + 7 for f in range(8)]
    assert residuals == [7, 1, -3, -5, -5, -3, 1, 7] and sum(r * r for r in residuals) == 168
    a = 9.81 / 24 ** 2 * 100
    assert round(a, 2) == 1.70 and round(math.sqrt(21) / 2 * a, 2) == 3.90
    assert 3 * 32 * 32 + 32 == 3104


def test_problem_by_hand():
    assert (16 * 64) ** 2 == 1_048_576 and 16 * 64 ** 2 + 64 * 16 ** 2 == 81_920
    F, N = 120, 256
    assert round(F * N / (F + N), 1) == 81.7
    assert (F * N) ** 2 == 943_718_400 and 4 * (F * N) ** 2 == 3_774_873_600
    assert F * N ** 2 + N * F ** 2 == 11_550_720 and 4 * 11_550_720 == 46_202_880
    assert 4 * 512 * 64 * 64 == 8_388_608 and 2 * 512 ** 2 * 64 == 33_554_432 and 2 * 36_864 * 64 == 4_718_592
    assert round((33_554_432 + 8_388_608) / (4_718_592 + 8_388_608), 1) == 3.2
    assert 4 * 2048 ** 2 * 4 / 1e6 == pytest.approx(67.1, abs=0.1)
    assert round(0.81 - 0.19, 2) == 0.62 and round(2.81 - 0.81, 2) == 2.00


@pytest.mark.reference
def test_scripts_print_the_quoted_digits():
    out = run("block_params.py")
    assert "d=32: PyTorch 4,288, by hand 4,288" in out and "d=64: PyTorch 16,768" in out
    out = run("zero_grad.py")
    assert "attn.out.weight    gradient norm 1.61e-01" in out and "attn.out.bias      gradient norm 6.70e-02" in out
    assert out.count("gradient norm 0.00e+00") == 8
    out = run("causal.py")
    assert "TemporalBlock        change per frame: 0.11 0.09 0.09 0.07 0.08 3.19 0.09 0.08" in out
    assert "CausalTemporalBlock  change per frame: 0.00 0.00 0.00 0.00 0.00 3.12 0.17 0.14" in out
    out = run("temporal_conv.py")
    assert "conv      parameters 3,104" in out and "conv      change per frame: 0.74 0.90 0.00" in out
    assert "attention change per frame: 2.80 0.05" in out
    out = run("acceleration.py")
    assert "track error 0.229" in out and "track error 0.458" in out
    out = run("resample.py")
    assert "r=1: track error quartiles  0.93  1.42  1.91 px" in out and "2.68 px" in out
    assert "r=4: track error quartiles  0.53  0.70  1.13 px;  99% square frames" in out and "1.20 px" in out


def test_solutions_quote_the_script_digits():
    for text in ("0.161 and 0.067", "(0.07 to 0.11, and 3.19", "(3.12, 0.17, 0.14)", "(0.74 and 0.90)",
                 "0.229 for $a = 0.1$ and 0.458", "1.42 pixels and frame 1 lands 2.68", "0.70 pixels and 1.20",
                 "2.57 pixels from the given square"):
        assert text in SOL, text
