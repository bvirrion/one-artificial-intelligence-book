"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "01-what-generative-modelling-is"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("its average log-likelihood is $-19.4$", "s04_bandwidth", "0.003      2.276   -19.359"),
    ("far below the $-3.5$ of a single wide Gaussian", "s09_coverage", "mixture of 1         -3.540"),
    ("The second model scores $-0.29$", "s09_coverage", "mixture of 8         -0.286"),
    ("nearly two thirds of its samples", "s08_too_few", "high-quality share 0.359"),
    ("for the truth itself: $-0.275$ on the test points", "s01_points", "on the test points: -0.275"),
    ("Seven of the 2\\,000 test points fell into cells", "s02_histogram", "test points in empty cells: 7"),
    ("Of the 900 cells, 801 are empty", "s02_histogram", "cells: 900, empty: 801"),
    ("the test log-likelihood of $-0.322$ is close to the ceiling", "s03_kernels", "test log-likelihood:  -0.322"),
    ("printed training log-likelihood of 2.276", "s04_bandwidth", "0.003      2.276"),
    ("The test log-likelihood peaks at 0.05", "s04_bandwidth", "-0.322 at bandwidth 0.05"),
    ("The tiny bandwidth's samples score $-0.326$", "s05_sample_kde", "bandwidth 0.003: mean true log-density  -0.326"),
    ("The best bandwidth's samples score $-0.590$", "s05_sample_kde", "bandwidth  0.05: mean true log-density  -0.590"),
    ("and score $-20.2$", "s05_sample_kde", "mean true log-density -20.175"),
    ("lands $0.011$ from the nearest training point", "s06_copies", "nearest training point 0.0110"),
    ("scores $-3.54$ (we fit it in", "s09_coverage", "mixture of 1         -3.540"),
    ("15.8 nats per point better", "s09_coverage", "kernels, h = 0.003  -19.359"),
    ("Only 5\\,\\% of test points lie within 0.0027", "s06_copies", "test distances): 0.0027"),
    ("The tiny bandwidth puts 37.2\\,\\% there", "s06_copies", "copy rate 0.372"),
    ("put 2.9\\,\\% and 0.4\\,\\%", "s06_copies", "copy rate 0.029"),
    ("put 2.9\\,\\% and 0.4\\,\\%", "s06_copies", "copy rate 0.004"),
    ("sit about three times closer", "s06_copies", "median distance 0.0033"),
    ("The mixture scores $-0.286$ on test points", "s07_gmm", "8 components: test log-likelihood -0.286"),
    ("The test log-likelihood of $-1.899$", "s08_too_few", "4 components: test log-likelihood -1.899"),
    ("at distance 2.01 from the origin", "s08_too_few", "origin 2.01 1.60 1.86 1.84"),
    ("at 1.60, 1.84 and 1.86", "s08_too_few", "origin 2.01 1.60 1.86 1.84"),
    ("Only 35.9\\,\\% of the samples land", "s08_too_few", "high-quality share 0.359"),
    ("the five clusters with 63 or more are covered", "s08_too_few", "[40, 44, 88, 84, 269, 101, 63, 29]"),
    ("The best bandwidth, 0.15, adds noise", "s11_digits", "best bandwidth 0.15"),
    ("nearest training digit, 1.021", "s11_digits", "test images: median distance 1.021"),
    ("in 99.7\\,\\% of cases its nearest training image", "s11_digits", "were made from: 0.997"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in out(step), (step, line)


def test_the_gap_and_ratios_follow_from_the_printed_numbers():
    assert abs((-3.540 + 19.359) - 15.8) < 0.05  # nats per point
    assert abs(0.0110 / 0.0033 - 3.33) < 0.01  # three times closer
    assert round(0.372 / 0.05) == 7  # seven times more
    assert abs((1 - 0.359) - 0.641) < 1e-9  # nearly two thirds outside the clusters
