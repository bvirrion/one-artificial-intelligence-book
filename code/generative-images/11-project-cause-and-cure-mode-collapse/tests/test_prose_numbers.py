"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the
output; derived numbers are recomputed from the outputs and the figure CSVs."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "11-project-cause-and-cure-mode-collapse"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("recovers 8, 10, 16, 12 and 10 of the 25 modes", "s03_collapse",
     "seed 2: 16 of 25 modes, high-quality share 0.789"),
    ("the audit finds 0.988 to 0.994", "s02_audit", "seed 2: true samples 25 modes, quality 0.994"),
    ("the blurred data keep 25 modes at 0.601", "s02_audit", "blurred by 0.1: 25 modes, quality 0.601"),
    ("six modes by our rule and ten by the one-sample rule", "s02_audit",
     "planted collapse: 6 modes, quality 0.965; one-sample rule: 10 modes"),
    ("8 to 16 modes of 25, shares 0.59 to 0.79", "s03_collapse",
     "seed 0:  8 of 25 modes, high-quality share 0.591"),
    ("At 16 units the generator holds 8 to 10 modes", "s04_cause",
     "generator width 16     modes  9 10  9  8 10"),
    ("at 64 it holds 12 to 20", "s04_cause", "generator width 64     modes 12 16 12 12 20"),
    ("at 128 it holds 16 to 23 with shares of 0.72 to 0.86", "s04_cause",
     "generator width 128    modes 16 23 19 19 19   quality 0.86 0.86 0.82 0.72 0.85"),
    ("4 to 8 modes", "s04_cause", "5 discriminator steps  modes  6  4  5  8  5"),
    ("keeps 6 to 11 modes at shares of 0.24 to 0.42", "s04_cause",
     "generator rate 1e-4    modes  7  7  6  9 11   quality 0.27 0.26 0.26 0.42 0.24"),
    ("0 to 3 modes at shares under 0.1", "s05_fixes", "WGAN-GP             1/0.02  3/0.07  0/0.03"),
    ("a mean of 16.2 against 11.2", "s06_table", "R1, 0.1            10 19 20 17 15   16.2  +5.0"),
    ("Spectral normalisation gains 1.2 modes", "s06_table", "12.4  +1.2"),
    ("the faster discriminator, 6.4 on average", "s06_table", "6.4  -4.8"),
    ("unrolling, 7.6; and the minibatch feature, 10.2", "s06_table", "7.6  -3.6"),
    ("raises the share from 0.706 to 0.815", "s06_table", "0.815  +0.109"),
    ("R1's gain in modes, by 2, 9, 4, 5 and 5", "s06_table", "R1, 0.1            10 19 20 17 15"),
    ("Each gets $p = 0.065$", "s06_table", "+5.0 0.065"),
    ("unrolling recovers 13 modes against 10 without it", "s05_fixes",
     "unrolled, 5 steps   4/0.91  5/0.88  6/0.25 10/0.88 13/0.85"),
    ("recover 15 to 24 modes, a mean of 20.6, but at shares of 0.37 to 0.66", "s07_combine",
     "R1 and batch 1024          15/0.37 20/0.58 22/0.58 22/0.66 24/0.58  mean 20.6 modes"),
    ("at shares of 0.86 to 0.89", "s07_combine",
     "25/0.89 25/0.86 25/0.88 25/0.88 25/0.87  mean 25.0 modes"),
    ("the classifier is sure of 74\\,\\% of real test images", "s08_images",
     "test images    classes 10 of 10, sure 0.737"),
    ("with a sure share of 0.19", "s08_images", "VAE, chapter 6 classes  4 of 10, sure 0.191"),
    ("give spreads of 0.70 to 1.00", "s09_hidden",
     "spread 0.76 0.90 0.84 0.93 0.83 1.00 0.70 0.87 1.00 0.93"),
    ("at 0.52 and 0.26", "s09_hidden", "GAN            classes  2, sure 0.28; spread 0.52"),
    ("fail the spread at 0.12 to 0.31", "s09_hidden",
     "spread 0.18 0.28 0.16 0.19 0.15 0.16 0.12 0.31 0.16 0.23"),
    ("recovers 16 to 25 modes and fails on three seeds of five", "s10_acceptance_run",
     "width 128, 10,000 steps 16/0.918 23/0.922 20/0.931 25/0.934 19/0.908 pass: False"),
    ("at shares of 0.920 to 0.938 on four seeds, and on seed 3 it recovers 18 at 0.580",
     "s10_acceptance_run", "25/0.931 25/0.920 25/0.938 18/0.580 25/0.924 pass: False"),
    ("pass the acceptance test on all five seeds, with every sample of high quality",
     "s10_acceptance_run", "25/1.000 25/1.000 25/1.000 25/1.000 25/1.000 pass: True"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_derived():
    assert "$1 - e^{-9/2} = 0.989$" in TEX and round(1 - math.exp(-4.5), 3) == 0.989
    assert round(2 / 2 ** 5, 4) == 0.0625
    assert "75 stray samples" in TEX and 2500 - int(2500 * 0.97) == 75
    assert "a gain of 30\\,\\%" in TEX and (13 - 10) / 10 == 0.3
    assert "Ten standard deviations are 0.5" in TEX and 10 * 0.05 == 0.5


def test_fixes_csv_means():
    means = list(csv.DictReader((FIG / "fixes_mean.csv").open()))
    assert [m["modes"] for m in means] == ["11.20", "1.60", "12.40", "16.20", "6.40", "10.20",
                                         "7.60", "11.20"]
    assert means[7]["quality"] == "0.815" and means[0]["quality"] == "0.706"
