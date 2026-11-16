"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "04-vq-vae"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("with a mean squared distance of 1.509", "s01_quantise", "random codes   error 1.509"),
    ("and the error falls to 0.166", "s01_quantise", "after k-means  error 0.166"),
    ("and serves both, 513 points", "s01_quantise", "  0  237  513"),
    ("at a loss of 2.198", "s02_no_grad", "step 500  loss 2.198  gradient norms: encoder none"),
    ("the loss falls from 4.0 to between 0.6 and 0.9", "s03_straight_through", "step 200  loss 0.596"),
    ("the loss falls from 4.0 to between 0.6 and 0.9", "s03_straight_through", "step 300  loss 0.881"),
    ("from 1.1 to 13.2", "s03_straight_through", "encoder 13.1735, codebook none"),
    ("three of the eight are never chosen", "s03_straight_through", "codes used: 5 of 8"),
    ("the loss falls to 0.301 on 6 codes", "s04_losses", "beta 0.25: reconstruction 0.301, codes used 6 of 8"),
    ("to 0.168 on 7", "s04_losses", "beta 2.0: reconstruction 0.168, codes used 7 of 8"),
    ("ends on 2 codes with an error of 2.322", "s04_losses", "beta 20.0: reconstruction 2.322, codes used 2 of 8"),
    ("ends at 0.0073", "s05_train", "test error 0.0073"),
    ("they use 34 to 46 codes out of 512", "s05_train", " 500          0.0107     34"),
    ("they use 34 to 46 codes out of 512", "s05_train", "3000          0.0072     46"),
    ("the model uses 47 codes; 465 are never chosen", "s06_collapse", "codes used 47 of 512; perplexity 28.5"),
    ("The most used code takes 23.4", "s06_collapse", "the  1 most used codes take 23.4%"),
    ("Here the perplexity is 28.5", "s06_collapse", "perplexity 28.5"),
    ("raise the perplexity about tenfold, to 271 and 321", "s07_kmeans_init", "codes used 461 of 512; perplexity 270.6"),
    ("raise the perplexity about tenfold, to 271 and 321", "s09_reset", "codes used 509 of 512; perplexity 320.8"),
    ("lower the error from 0.0073 to 0.0058", "s10_compare", "dead-code reset       0.0058         509"),
    ("against 98 for training", "s10_compare", "plain                 0.0073          47        28.5                98"),
    ("3 seconds for one $k$-means", "s10_compare", "k-means init          0.0058         461       270.6               101"),
    ("23 for the resets", "s10_compare", "320.8               121"),
    ("46 seconds more", "s10_compare", "EMA codebook          0.0076          51        29.9               144"),
    ("saves 0.67 bits of the 9", "s11_prior", "uniform 9.00, code frequencies 8.33, PixelCNN prior 5.11"),
    ("8.96 from the nearest training image", "s12_sample", "codes drawn independently   decoded: 8.96"),
    ("Codes from the PixelCNN decode to garments, at 4.23", "s12_sample", "codes from the PixelCNN     decoded: 4.23"),
    ("as close to the data as real images, 3.77", "s12_sample", "nearest training image 3.77"),
    ("decoded codes of real images, 3.37", "s12_sample", "the test images' own codes  decoded: 3.37"),
    ("under the prior they cost 250", "s13_bits", "49 codes under the PixelCNN prior            250 bits per image"),
    ("a mean squared error of 0.0058, not the image", "s13_bits", "mean squared error of 0.0058, not exactly"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in out(step), (step, line)


def test_derived_numbers():
    gap = 4 * math.sin(math.pi / 8)
    assert f"{gap:.2f}" == "1.53" and f"{(gap / 2) ** 2 + 0.02:.2f}" == "0.61"
    assert 0.25 < 513 / 2000 < 0.26 and 0.15 < 513 / 2000 * ((gap / 2) ** 2 + 0.02) < 0.166
    assert 512 - 47 == 465 and 64 * 49 == 3136 and 2000 * 49 == 98000
    assert round(100 * (1 - 0.0058 / 0.0073)) == 21
    assert (101 - 98, 121 - 98, 144 - 98) == (3, 23, 46)
    assert f"{9 - 8.33:.2f}" == "0.67" and f"{9 - 5.11:.2f}" == "3.89"
    assert round(6272 / 441) == 14 and round(6272 / 250) == 25 and round(0.726 * 784) == 569
    assert 8.96 / 3.77 > 2  # more than twice as far
