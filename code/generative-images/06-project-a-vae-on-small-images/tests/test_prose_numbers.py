"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "06-project-a-vae-on-small-images"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")

CLAIMS = [
    ("the classifier is sure of only 73.7\\,\\% of them", "s01_acceptance", "confident  0.737 pass  frechet  3.013"),
    ("noise lands at a distance of 867", "s01_acceptance", "frechet 866.856 FAIL"),
    ("The untrained reconstruction term, 547.8 nats", "s02_conv_vae", "reconstruction 547.8, KL 0.83"),
    ("The code spends 37.2 nats per image", "s03_train", "test: rate 37.2, distortion 241.9, ELBO -279.1 nats; rebuild error 0.0160"),
    ("the rate falls from 78.7 to 11.4 nats and the distortion rises from 220.1 to 293.7", "s04_beta_grid",
     "0.25   78.7       220.1 -298.8         0.0096            98"),
    ("with rates of 56.5 and 22.2", "s04_beta_grid", "2.00   22.2       263.5 -285.6         0.0216            49"),
    ("the means spread 3.0 and 2.5 against the prior's 1.0", "s05_latent_map",
     "encoder means: length  5.89, spread along the two directions 2.99, 2.54"),
    ("variances between 0.34 and 1.38", "s06_aggregate", "mean within 0.80 of 0, variance 0.34 to 1.38"),
    ("96.3\\,\\% accuracy at $\\beta = 0.25$, 90.6\\,\\% at $\\beta = 1$ and 75.7\\,\\% at $\\beta = 4$", "s06_aggregate",
     "the classifier tells q(z) from p(z) with accuracy 0.757"),
    ("its Frechet distance is 521.4, worse than $\\beta = 1$'s 457.5", "s07_holes", "0.25  0.341   521.44       0.606    23.33"),
    ("both kinds of samples are poor, 600.5 and 452.7", "s07_holes", "4.00  0.044   600.53       0.067   452.70"),
    ("44.65, under a tenth of its prior's distance", "s09_tradeoff", "0.25   0.0096      0.327   520.12       0.529    44.65"),
    ("its Frechet distance is 44.65 against 20", "s10_acceptance_run",
     "rebuild  0.010 pass  confident  0.529 FAIL  frechet 44.651 FAIL  copy  0.967 pass"),
    ("its Frechet distance, 4.0, beats every model", "s10_acceptance_run", "frechet  4.011 pass  copy  0.000 FAIL"),
    ("6.5\\,\\% of samples to shirts, against 11.2\\,\\%", "s11_cannot",
     "samples      0.120   0.100   0.119   0.097   0.099   0.079   0.065"),
    ("0.056 against 0.089 for real images", "s11_cannot", "rebuilds             0.0565                 0.0385"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in out(step), (step, line)


def test_derived_numbers():
    assert f"{784 * math.log(2):.1f}" == "543.4" and f"{37.2 / math.log(2):.1f}" == "53.7"
    assert round(-279.1 + 285.2, 1) == 6.1 and round(-279.1 + 285.6, 1) == 6.5
    assert round(0.0414 / 0.0096) == 4
    assert [round(a / b, 1) for a, b in ((521.44, 23.33), (457.52, 100.87), (600.53, 452.70))] == [22.4, 4.5, 1.3]
    assert round(455.14 / 109.92) == 4 and round(44.65 / 4.011) == 11 and 44.65 / 520.12 < 0.1
    assert round(100 * 0.0565 / 0.0890) == 63 and 35 <= 100 * 0.0362 / 0.1026 < 36 and 37 <= 100 * 0.0385 / 0.1026 < 38
    assert [round(100 * (1 - b / a)) for a, b in ((78.7, 56.5), (37.2, 22.2), (22.2, 11.4))] == [28, 40, 49]
