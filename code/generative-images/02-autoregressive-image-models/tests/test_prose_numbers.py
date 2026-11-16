"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "02-autoregressive-image-models"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("a loss of 0.003 bits per pixel on the training digits and 0.005", "s06_centre", "train 0.003, test 0.005"),
    ("every one of the hundred is blank", "s06_centre", "share of pixels at 0: 1.000"),
    ("1\\,400 training digits and 397 test digits", "s01_sequence", "train (1400, 1, 8, 8) test (397, 1, 8, 8)"),
    ("2.43 bits per pixel on test digits, against 4.09", "s02_count", "test 2.433 bits per pixel"),
    ("2.43 bits per pixel on test digits, against 4.09", "s02_count", "17 levels: 4.087"),
    ("$\\log_2 17 = 4.087$", "s02_count", "4.087 bits per pixel"),
    ("1.86 bits per pixel on test digits, 0.58 below", "s05_train", "test 1.857 bits per pixel"),
    ("its training score of 1.79 and its test score of 1.86", "s05_train", "train 1.791, test 1.857"),
    ("47\\,121 parameters", "s04_network", "parameters: 47121"),
    ("A test loss of 0.005 bits per pixel, and samples that are all zero", "s06_centre", "pixels at 0: 1.000"),
    ("the canvas pixel itself three times in four", "s06_centre", "canvas pixel itself: 0.746"),
    ("Mask B fails on all 64 pixels", "s07_test", "first mask B: 64 violations [(0, 0), (1, 1), (2, 2)]"),
    ("Mask A passes", "s07_test", "first mask A: 0 violations"),
    ("Three earlier pixels, up and to the right", "s08_blind_spot", "3 of 36 earlier pixels unseen"),
    ("No violations, no unseen pixel, and 1.80 bits per pixel", "s09_gated", "test 1.801 bits per pixel"),
    ("No violations, no unseen pixel", "s09_gated", "unseen earlier pixels over all 64 outputs: 0"),
    ("It also has twice as many parameters", "s09_gated", "parameters: 99473"),
    ("about two dozen training steps", "s10_sample", "training steps' worth"),
    ("which scores 0.972 on real test digits", "s11_class", "judge accuracy on test digits: 0.972"),
    ("It agrees with 94 of the 100 requested classes", "s11_class", "requested class: 0.940 of 100"),
    ("\\texttt{The size of tensor a (100) must match the size of tensor b (10)}", "s11_class",
     "The size of tensor a (100) must match the size of tensor b (10)"),
    ("0.73 bits per pixel against 3 for a uniform guess", "s12_fashion", "test 0.726 bits per pixel (uniform 3.000)"),
    ("Training took about ten minutes", "s12_fashion", "training: 1500 steps,"),
    ("drawing four images took 784 forward passes", "s12_fashion", "sampling 4 images: 784 forward passes"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in out(step), (step, line)


def test_derived_numbers():
    assert round(2.433 - 1.857, 2) == 0.58 and round((2.433 - 1.857) * 64) == 37
    assert abs(99473 / 47121 - 2) < 0.15  # twice as many parameters
    ratio = float(re.search(r"(\d+) training steps' worth", out("s10_sample")).group(1))
    assert 18 <= ratio <= 30  # about two dozen, a measured number
    assert round(0.746 * 4) == 3
    assert math.isclose(math.log2(17), 4.087, abs_tol=5e-4)
    seconds = float(re.search(r"training: 1500 steps, (\d+) s", out("s12_fashion")).group(1))
    assert 450 <= seconds <= 800  # about ten minutes
    assert 28 * 28 // 64 == 12  # twelve times the pixels
    four = float(re.search(r"784 forward passes, ([\d.]+) s", out("s12_fashion")).group(1))
    assert 10 <= four <= 25 and "784 forward passes, 16 seconds" in TEX
