"""Every numerical answer in the solutions file, recomputed."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
SOLUTIONS = " ".join((HERE.parents[2] / "parts/language-models/solutions/11-sampling.tex").read_text(encoding="utf8").split())
SOLUTIONS = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOLUTIONS)  # term links off


def script(name):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          env=env).stdout


def test_temperature_table():
    out = script("temperature_table.py")
    assert "T 0.5: 0.865 0.117 0.016 0.002  entropy 0.455  e^H 1.58" in out
    assert "T 1.0: 0.644 0.237 0.087 0.032  entropy 0.948  e^H 2.58" in out
    assert "T 2.0: 0.455 0.276 0.167 0.102  entropy 1.245  e^H 3.47" in out
    assert "0.455 nats and $e^H = 1.58$" in SOLUTIONS and "(0.455, 0.276, 0.167, 0.102), 1.245, $e^H = 3.47$" in SOLUTIONS


def test_filters_by_hand():
    out = script("filters_by_hand.py")
    assert "top-k 2: [0.714, 0.286]" in out and "top-p 0.8: 3 tokens [0.588, 0.235, 0.176] mass 0.85" in out
    assert "off by one: 2 tokens, mass 0.7" in out
    assert "(0.588, 0.235, 0.176)" in SOLUTIONS


def test_penalty_shift():
    out = script("penalty_shift.py")
    assert "shift +0: before 0.867 0.117 0.016  after 0.885 0.101 0.013" in out
    assert "shift +5: before 0.867 0.117 0.016  after 0.944 0.047 0.009" in out
    assert round(0.117 - 0.101, 3) == 0.016 and round(0.117 - 0.047, 3) == 0.070


def test_problem_table():
    out = script("problem_table.py")
    for row in ["temperature 1.0          0.635 0.234 0.086 0.032 0.012 0.002   e^H 2.75",
                "temperature 0.5          0.865 0.117 0.016 0.002 0.000 0.000   e^H 1.58",
                "temperature 2.0          0.420 0.255 0.154 0.094 0.057 0.021   e^H 4.33",
                "temperature 100.0        0.171 0.169 0.168 0.166 0.164 0.161   e^H 6.00",
                "top-k 2                  0.731 0.269 0.000 0.000 0.000 0.000   e^H 1.79",
                "top-p 0.9                0.665 0.245 0.090 0.000 0.000 0.000   e^H 2.30",
                "top-p 0.9 at T 0.5       0.881 0.119 0.000 0.000 0.000 0.000   e^H 1.44",
                "top-p 0.9 then T 2       0.506 0.307 0.186 0.000 0.000 0.000   e^H 2.77",
                "T 2 then top-p 0.9       0.455 0.276 0.167 0.102 0.000 0.000   e^H 3.47",
                "penalty 1.2 on A, F      0.514 0.312 0.115 0.042 0.016 0.001   e^H 3.19",
                "divide both by 1.2       0.513 0.311 0.115 0.042 0.015 0.003   e^H 3.23",
                "lifted by 3, penalty     0.391 0.391 0.144 0.053 0.019 0.003   e^H 3.53",
                "off by one, top-p 0.9: [0.731, 0.269, 0.0, 0.0, 0.0, 0.0]",
                "off by one, top-p 0.6: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]",
                "u 0.95: temperature 1 draws C, top-k 2 draws B",
                "entropy at T 1: 1.010, log p(A) -0.453"]:
        assert row in out, row


def test_problem_by_formula():
    z = [3, 2, 1, 0, -1, -3]

    def softmax(v):
        w = [math.exp(x) for x in v]
        return [x / sum(w) for x in w]

    p = softmax(z)
    assert round(p[5], 4) == 0.0016
    assert round(softmax([2.5, 2, 1, 0, -1, -3.6])[5], 4) == 0.0012
    assert round(softmax([2.5, 2, 1, 0, -1, -2.5])[5], 4) == 0.0035
    assert round(sum(p[:3]), 3) == 0.955 and round(sum(softmax([x / 2 for x in z])[:3]), 3) == 0.829
    assert 3 / 1.5 == 2 and 3 / 1.2 > 2
    assert round(-1.54 - -3.00, 2) == 1.46 and round(-0.453 - -1.010, 2) == 0.56


@pytest.mark.reference
def test_common_draws():
    out = script("common_draws.py")
    assert "top-k 40, seed 2       equal to temperature 1, seed 2: 32.2%  common start 10.6 tokens" in out
    assert "top-p 0.9, seed 2      equal to temperature 1, seed 2: 33.0%  common start 9.4 tokens" in out
    assert "temperature 1, seed 3  equal to temperature 1, seed 2: 1.4%  common start 0.6 tokens" in out


@pytest.mark.reference
def test_penalty_offset():
    out = script("penalty_offset.py")
    assert "  -10      5   0.188     0.058     -1.47      1.90" in out
    assert "   +0      0   0.009     0.087     -1.80      2.18" in out
    assert "  +10      0   0.000     0.115     -2.22      2.65" in out


@pytest.mark.reference
def test_feedback_base():
    out = script("feedback_base.py")
    assert "small repetition 1-4: 0.159 0.156 0.158 0.157" in out
    assert "base  repetition 1-4: 0.227 0.233 0.236 0.236" in out


@pytest.mark.reference
def test_match_temperature():
    out = script("match_temperature.py")
    assert "validation text  log-prob -2.79  back-off 2.60" in out
    assert "temperature 0.90  log-prob -2.68  back-off 3.41  repeat 0.002" in out
    assert "temperature 0.95  log-prob -2.91  back-off 3.60  repeat 0.001" in out
    assert "temperature 0.60  log-prob -1.98  back-off 2.53  repeat 0.022" in out
    assert "temperature 0.70  log-prob -2.13  back-off 2.67  repeat 0.008" in out
    assert round(0.90 + 0.05 * (2.79 - 2.68) / (2.91 - 2.68), 2) == 0.92
    assert round(0.6 + 0.1 * (2.60 - 2.53) / (2.67 - 2.53), 2) == 0.65


@pytest.mark.reference
def test_temperature_scaling():
    out = script("temperature_scaling.py")
    assert "405,568 validation tokens" in out and "temperature 1.00  loss 2.9237" in out
    assert "temperature 0.95  loss 2.9247" in out and "mean entropy at temperature 1: 2.9675" in out
    assert round(2.9675 - 2.9237, 3) == 0.044
