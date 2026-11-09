"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/16-convolutions.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/16-convolutions"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the network's score falls from 77.7 to 30.7\\,\\%", "s01_shift_mlp", "MLP       0.777 0.716 0.509 0.307"),
    ("71.6\\,\\% one pixel to the right, 30.7\\,\\% at three, 16.9\\,\\% at six", "s01_shift_mlp", "0.185 0.169"),
    ("The same score at every shift, and a centre that moved by 0.00 pixels", "s02_wrong_shift",
     "MLP       0.777 0.777 0.777 0.777 0.777 0.777 0.777"),
    ("a centre that moved by 0.00 pixels", "s02_wrong_shift", "moved by   0.00  0.00  0.00  0.00  0.00  0.00  0.00"),
    ("A $28\\times28$ image gives a $26\\times26$ feature map", "s03_by_hand", "image (28, 28) -> feature map (26, 26)"),
    ("the feature map reaches $-2.6$", "s03_by_hand", "-0.17  0.36 -0.62 -2.60"),
    ("which the program prints as $-2.17$", "s03_by_hand", "-0.24  0.20 -2.17 -2.47"),
    ("The loops, the product and \\texttt{conv2d} agree exactly", "s04_three_ways", "loops against conv2d    0.0e+00"),
    ("With the filter flipped, the result differs by up to 5.2", "s04_three_ways", "conv2d, kernel flipped  5.2e+00"),
    ("All 864 shapes agree, and the 108 cases", "s05_output_size",
     "864 shapes agree with the formula; 108 kernels too big for the image raise"),
    ("20\\,490 parameters, against 203\\,530 for the perceptron", "s06_first_cnn", "CNN total   20490"),
    ("20\\,490 parameters, against 203\\,530 for the perceptron", "s06_first_cnn", "MLP total  203530"),
    ("with 160 parameters", "s06_first_cnn", "Conv2d     (64, 16, 28, 28)      160 parameters"),
    ("the flattened size to 288", "s07_flatten_crash", "Flatten    (64, 288)"),
    ("a batch of 64 rows of 288 numbers, and a weight matrix that expects 1\\,568", "s07_flatten_crash",
     "mat1 and mat2 shapes cannot be multiplied (64x288 and 1568x10)"),
    ("It scores 85.8\\,\\% against 77.7\\,\\%, falls to 43.4\\,\\% at three pixels, and to 20.7\\,\\% at six",
     "s08_train_cnn", "CNN       0.858 0.832 0.726 0.434 0.297 0.238 0.207"),
    ("the test score is 81.7\\,\\%; with \\texttt{permute}, 84.9\\,\\%", "s09_nhwc",
     "reshape: equal to the original: False   test accuracy 0.817"),
    ("with \\texttt{permute}, 84.9\\,\\%", "s09_nhwc", "permute: equal to the original: True   test accuracy 0.849"),
    ("With circular padding the two orders agree exactly", "s10_equivariance", "padding circular  largest gap 0.0e+00"),
    ("With zeros, four columns differ, by up to 0.44", "s10_equivariance",
     "padding zeros     largest gap 4.4e-01   columns that differ: [0, 2, 3, 27]"),
    ("odd shifts give one that no shift matches, off by 0.58", "s11_pooling",
     "shift 1:  pooled map off by 0.58   average of the convolution off by 2e-09   average of the pooled map off by 0.007"),
    ("Even shifts give a pooled map that is an exact shift", "s11_pooling", "shift 2:  pooled map off by 0.00"),
    ("The formula gives 10; the gradient reaches exactly a $10\\times10$ square", "s12_receptive_field",
     "measured: rows 9-18, columns 9-18 -> 10 x 10 pixels"),
    ("Its central $4\\times4$, 16\\,\\% of the area, holds 30\\,\\% of the gradient", "s12_receptive_field",
     "share of the gradient in the central 4 x 4: 0.30, for 0.16 of the area"),
    ("the loss stays at $\\ln 2$ and the score at chance", "s13_far_pixels",
     "dilations (1, 1, 1, 1): receptive field  9  last loss 0.694  test accuracy 0.495"),
    ("the same number of weights scores 100\\,\\%", "s13_far_pixels",
     "dilations (1, 2, 4, 8): receptive field 31  last loss 0.001  test accuracy 1.000"),
    ("the flattening CNN still falls, from 85.4 to 48.1\\,\\% at three pixels", "s14_invariant",
     "CNN       0.854 0.825 0.754 0.481"),
    ("The averaging one falls from 66.6 to 63.5\\,\\%", "s14_invariant", "averaged  0.666 0.658 0.628 0.635 0.620 0.594"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert "$-0.59 - 1.24 + 0.08 - 0.62 + 0.19 = -2.18$" in TEX
    assert round(-1 * 0.59 + 0.00 - 2 * 0.62 + 2 * 0.04 - 1 * 0.62 + 0.19, 2) == -2.18
    assert "42 points lost at three pixels, against 47" in TEX
    assert round(100 * (0.858 - 0.434)) == 42 and round(100 * (0.777 - 0.307)) == 47
    assert "It loses 3.2 points" in TEX and round(100 * (0.849 - 0.817), 1) == 3.2
    assert "ten times fewer" in TEX and round(203_530 / 20_490) == 10
    assert "Three quarters of them are in the last linear layer" in TEX and round(15_690 / 20_490, 2) == 0.77
    assert "and pays for it with 19 points" in TEX and round(100 * (0.854 - 0.666)) == 19
    assert "the same 7\\,154 parameters reach a field of $1 + 2(1+2+4+8) = 31$" in TEX
    assert 160 + 3 * (16 * 16 * 9 + 16) + 16 * 2 + 2 == 7154 and 1 + 2 * (1 + 2 + 4 + 8) == 31
    assert "The two dots span 11 columns, so a unit with a field of 9" in TEX


def test_timings_are_on_the_laptop_and_in_the_ratio_of_the_text():
    secs = [int(v) for v in re.findall(r"parameters, (\d+) s", out("s08_train_cnn"))]
    assert "On this laptop, the CNN takes 15 seconds to the perceptron's 3" in TEX
    assert 2 <= secs[1] / secs[0] <= 10


def test_figure_data_matches_the_steps():
    with (FIG / "shift.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["mlp"] for r in rows] == "0.777 0.716 0.509 0.307 0.214 0.185 0.169".split()
    assert [r["averaged"] for r in rows] == "0.666 0.658 0.628 0.635 0.620 0.594 0.543".split()
    with (FIG / "field.csv").open() as f:
        field = [r for r in csv.DictReader(f) if float(r["g"]) > 0]
    xs, ys = {int(r["x"]) for r in field}, {int(r["y"]) for r in field}
    assert xs == ys == set(range(9, 19)) and max(float(r["g"]) for r in field) == 1.0
    with (FIG / "filters.csv").open() as f:
        filters = list(csv.DictReader(f))
    values = [float(r["w"]) for r in filters if r["w"] != "nan"]
    assert len(values) == 16 * 9 and max(abs(v) for v in values) == 1.0
