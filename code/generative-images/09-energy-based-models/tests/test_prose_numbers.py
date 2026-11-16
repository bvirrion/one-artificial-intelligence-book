"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "09-energy-based-models"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("Run the same chains for 2\\,000 steps and they pile into five", "s09_short_run",
     "chains of 2000 steps from noise: modes 5"),
    ("varies only from 0.06 to 2.40", "s01_energy", "energy on [-3, 3]^2 from 0.06 to 2.40"),
    ("27.7\\,\\% of its mass lies outside that square", "s01_energy", "27.7% of the mass lies outside"),
    ("agree with autograd to $6 \\times 10^{-8}$", "s02_grad", "data term + model term: 5.96e-08"),
    ("get the spread right to 3\\,\\%", "s03_langevin", "spread 0.1028"),
    ("Their spread is 0.198, twice the true 0.1, and only 68\\,\\%", "s04_step_bias",
     "step 0.015: modes 8, near a cluster 0.684, spread 0.1980 (one Gaussian, in theory: 0.2000)"),
    ("against 0.1149, 0.1385 and 0.1980 measured", "s04_step_bias", "spread 0.1385 (one Gaussian, in theory: 0.1414)"),
    ("0.876 at a step of 0.005 and 0.457 at 0.015", "s05_mh", "step 0.015: accepted 0.457"),
    ("restores the spread at every step size, 0.0997 to 0.1004", "s05_mh", "step 0.005: accepted 0.876, modes 8, near a cluster 0.988, spread 0.1004"),
    ("$-0.514$ nats per point against $-0.315$", "s06_cd", "CD-10: test log-likelihood -0.514 (truth -0.315)"),
    ("with 92\\,\\% of their samples near one", "s06_cd", "modes 8, near a cluster 0.923"),
    ("energy on data drops from 2.74 to $-17.64$, its lowest point to $-28.59$", "s07_no_reg",
     "alpha 0.00, 2000 steps: energy on data  -17.64, lowest  -28.59; mass near the clusters 0.977;"
     " test log-likelihood -7.702"),
    ("from $-1.743$ to $-7.702$", "s07_no_reg", "alpha 0.00, 1000 steps: energy on data    2.74, lowest    0.11;"
     " mass near the clusters 0.516; test log-likelihood -1.743"),
    ("with 97.7\\,\\% of its mass within 0.3 of a cluster centre", "s07_no_reg", "mass near the clusters 0.977"),
    ("$-1.674$ against CD's $-0.514$", "s08_pcd", "PCD-10: test log-likelihood -1.674 (truth -0.315); long chains from noise:"
     " modes 7, near a cluster 0.429"),
    ("one cluster holds 1\\,183 of the 4\\,000 samples", "s09_short_run", "counts [247, 27, 282, 60, 1183, 153, 458, 25]"),
    ("the counts between 176 and 303", "s09_short_run", "counts [276, 176, 272, 228, 303, 211, 253, 198]"),
    ("The test log-likelihood is $-2.161$", "s09_short_run", "test log-likelihood -2.161"),
    ("a median distance to the nearest training digit of 1.71 against 1.02 for real test digits and 3.56 for noise",
     "s10_digits", "buffer              : energy  0.000, median distance to a training digit 1.713"),
    ("The 20-step chains from fresh noise are halfway, 2.37", "s10_digits", "20 steps from noise : energy  0.048,"
     " median distance to a training digit 2.368"),
    ("in 96.2\\,\\% of pairs at a noise of 0.05", "s11_denoise", "noise sd 0.05: mean energy 0.013; P(clean below noisy) 0.962"),
    ("in all but 0.1\\,\\% at 0.2", "s11_denoise", "noise sd 0.20: mean energy 0.053; P(clean below noisy) 0.999"),
    ("from 0.105 to 0.075 in 20 steps and 0.070 in 50", "s11_denoise", "50 descent steps on noisy digits (sd 0.2): mean pixel error 0.0699"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_derived():
    assert f"{1 - math.exp(2.9276 - 3.2520):.3f}" == "0.277"
    assert abs(0.1028 / 0.1 - 1) < 0.03
    assert round(-17.64 - (-28.59)) == 11
    assert round(100 * (1 - 0.876)) == 12 and round(100 * (1 - 0.457)) == 54
    assert round(100 * 1183 / 4000) == 30 and round(0.1980 / 0.1) == 2
