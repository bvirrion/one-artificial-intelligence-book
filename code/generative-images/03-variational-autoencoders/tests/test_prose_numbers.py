"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "03-variational-autoencoders"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("with spreads of 2.13 to 4.80 per unit", "s01_ae_recall", "std per unit from 2.13 to 4.80"),
    ("test images lie a median 3.77", "s01_ae_recall", "test images: median distance to the nearest training image 3.77"),
    ("decoded random codes 4.47", "s01_ae_recall", "codes: median distance to the nearest training image 4.47"),
    ("pays 1.63 nats for being narrow", "s02_encoder_dist", "closed form           0.0000  0.5000  2.1839  1.6342"),
    ("the reconstruction costs 543 nats", "s03_elbo", "by hand: 543.05 0.0274"),
    ("fifty million times larger", "s04_reparam", "variance ratio, score / reparameterised: 50827384"),
    ("the reconstruction 232.7, against 221.0", "s05_train", "test: reconstruction 232.7, KL 11.8"),
    ("the reconstruction 232.7, against 221.0", "s01_ae_recall", "test reconstruction: 221.0 nats"),
    ("The test ELBO is $-244.5$", "s05_train", "ELBO -244.5"),
    ("On the test images the code costs 11.8 nats", "s05_train", "KL 11.8"),
    ("The model learns to say almost nothing, 0.58 nats", "s06_wrong_scale", "sigma fixed   3.000: KL   0.58 nats"),
    ("MSE 0.0551, are closer to the mean image's 0.0860", "s06_wrong_scale", "MSE 0.0860"),
    ("the code takes 44.3 nats", "s06_wrong_scale", "sigma fixed   0.100: KL  44.30 nats"),
    ("A learned $\\sigma$, here 0.374", "s06_wrong_scale", "sigma learned 0.374"),
    ("The prior samples now sit a median 3.33", "s07_sample", "prior samples                       3.33     0.0577"),
    ("0.058 against 0.090 for real images", "s07_sample", "test images                         3.77     0.0901"),
    ("the reconstructions, at 0.062", "s07_sample", "reconstructions                     2.77     0.0623"),
    ("the KL falls from 38.5 to 5.9 nats and the active units from 16 to 4", "s09_active",
     " 4.0           247.5    5.9  -253.4              2.99     0.0495       4"),
    ("the prior samples are the farthest from real images, 4.06", "s09_active", " 0.1           221.0   38.5  -259.5              4.06"),
    ("1.838 bits per pixel against 2.216", "s10_collapse", "pixelcnn decoder   bound 1.838 bits/pixel, KL  0.00 nats, active 0"),
    ("1.838 bits per pixel against 2.216", "s10_collapse", "factorised decoder bound 2.216"),
    ("Annealing alone keeps 5.20 nats in the code and reaches a bound of 1.824", "s11_free_bits",
     "KL annealing       bound 1.824 bits/pixel, KL  5.20 nats"),
    ("Free bits keep 5.23 nats at a bound of 1.849", "s11_free_bits", "free bits 0.5      bound 1.849 bits/pixel, KL  5.23 nats"),
    ("Both together keep 6.82 nats", "s11_free_bits", "both               bound 1.842 bits/pixel, KL  6.82 nats"),
    ("rises by 1.29 nats from 1 to 10 draws and by 1.86 at 1\\,000", "s12_iw", "  10               -242.84            1.29"),
    ("Here the gap is at least 1.86 nats per image", "s12_iw", "1000               -242.27            1.86"),
    ("The amortisation gap, 1.40 nats, is nearly three times the approximation gap, 0.52", "s13_gap",
     "amortisation gap 1.40 nats, approximation gap 0.52 nats"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in out(step), (step, line)


def test_derived_numbers():
    assert math.isclose(784 * math.log(2), 543.4, abs_tol=0.05)
    assert round(232.7 - 221.0, 1) == 11.7
    assert round(11.8 - 5.9, 1) == 5.9 and round(247.5 - 232.7, 1) == 14.8
    assert round(38.5 - 16.6, 1) == 21.9 and round(227.8 - 221.0, 1) == 6.8
    assert abs(0.0577 / 0.0901 - 2 / 3) < 0.05  # a third less sharp
    assert 2.5 < 1.40 / 0.52 < 3  # nearly three times
    assert 1.86 / 244 < 0.01  # under 1 %
    assert 0.5 * (4 + math.exp(-1) - 1 + 1) == pytest.approx(2.1839, abs=1e-4)
