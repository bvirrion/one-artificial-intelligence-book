"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "05-normalising-flows"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("to within 0.006 on densities of up to 0.74", "s01_1d", "tanh     largest gap, histogram against formula: 0.0060 (peak density 0.739)"),
    ("Leaving out the determinant makes every density three times too large", "s02_2d_jacobian",
     "box at (0.0, 0.0): sampled 0.0537, formula 0.0531, formula without the determinant 0.1592"),
    ("one point already takes 80\\,ms", "s03_general_cost", "1024         80."),
    ("Both agree to rounding error, $10^{-16}$", "s05_invert", "largest log-determinant error 1.9e-16"),
    ("The flow's test log-likelihood is $-1.268$ per point, against $-1.196$", "s06_stack",
     "test log-likelihood per point: flow -1.2683, true density -1.1960"),
    ("The broken loss falls to 1.838", "s07_broken_det", "no log-determinant loss     1.838  log-likelihood   -13.416"),
    ("the spread of $f(x)$ is 0.003", "s07_broken_det", "spread of f(x) 0.003  samples' spread 6097.385"),
    ("only 83.5\\,\\% of its samples land within 3 standard deviations", "s08_ring",
     "ring8  test log-likelihood: flow  -0.731, true  -0.315;  modes 8 of 8, samples within 3 sd of a mode 0.835"),
    ("On the moons 98\\,\\% of samples land near the data", "s08_ring", "samples within 3 sd of a mode 0.983"),
    ("136.8, 159.0, 164.5 nats per digit", "s09_dequant", "step 1500: training log-likelihood    164.5, test   -500.1"),
    ("the test likelihood swings to $-996$", "s09_dequant", "test   -995.9 nats per digit"),
    ("86.8 and 65.4 nats per digit", "s09_dequant", "step 1500: training log-likelihood     86.8, test     65.4"),
    ("the bound converts to 2.612 bits per pixel", "s09_dequant", "dequantised flow: 2.612 bits per pixel"),
    ("Convolutions help: 2.212 bits per pixel", "s10_images", "checkerboard flow, 81168 parameters: 2.212 bits per pixel"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in out(step), (step, line)


def test_derived_numbers():
    assert math.isclose(math.log(2 * math.pi), 1.838, abs_tol=5e-4)
    assert round(-1.196 + 1.268, 3) == 0.072 and round(-0.315 + 0.731, 2) == 0.42
    assert f"{1 - math.exp(-4.5):.3f}" == "0.989"
    assert round(-13.416 + 1.268) == -12
    assert f"{-(65.4 - 64 * math.log(17)) / (64 * math.log(2)):.2f}" == "2.61"
    assert round(2.212 - 1.801, 2) == 0.41 and round(64 * 0.411) == 26
    assert math.isclose(1 / (2 * math.pi * 3), 0.0531, abs_tol=5e-5)
