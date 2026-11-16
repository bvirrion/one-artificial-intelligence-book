"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "18-project-from-points-to-small-images"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("differ from 9\\,000 others by 0.0038 in mean pixel and 0.044 in class shares", "s01_acceptance",
     "brightness 0.00382 pass  classes 0.0439 pass"),
    ("ends with a signal-to-noise ratio of 9.4", "s01_acceptance", "end SNR 9.39 FAIL"),
    ("uniform noise, 0.213 too bright", "s01_acceptance", "brightness 0.214 FAIL"),
    ("in counts from 391 to 455, and 84\\,\\% of the points", "s03_points",
     "on a cluster 0.841, counts 436 455 424 440 413 391 402 402"),
    ("The loss, about 1.53", "s03_points", "1.538 1.534 1.532"),
    ("from 0.271 in the first 1\\,000 steps to 0.155 in the last", "s04_images",
     "1,000 steps: 0.271 0.179 0.169 0.164 0.159 0.155"),
    ("keeps a signal scale of 0.603", "s05_planted", "signal scale 0.603"),
    ("arrives at step 100 as $\\mathcal{N}(-0.603, 0.798^2)$", "s05_planted", "N(-0.603, 0.798^2)"),
    ("$2.0 \\times 10^{-5}$, close to the original's $4.0 \\times 10^{-5}$", "s05_planted",
     "alpha_bar_T 2.04e-05"),
    ("a scale of 0.100", "s05_planted", "end SNR 1.00e-02, signal scale 0.100"),
    ("The mean pixel of the samples is 0.460 against 0.287", "s06_symptom",
     "mean pixel 0.4598 against 0.2865"),
    ("where 46\\,\\% of test images are", "s06_symptom", "1.000; test images 0.461"),
    ("calls 72.4 points more of them bags", "s06_symptom", "worst bag +0.724"),
    ("of which it calls 10.2\\,\\% bags", "s11_cannot", "bag             0.102"),
    ("fails three lines of four", "s06_symptom",
     "end SNR 0.571 FAIL  modes 8 pass  brightness 0.173 FAIL  classes 0.724 FAIL"),
    ("The copied schedule leaves 132.7 nats per image, 0.17 per pixel", "s07_find",
     "prior KL   132.690 nats per image, 1.69e-01"),
    ("The rescaled schedule leaves 0.006 nats, the original 0.011, and the SNR-0.01 schedule 2.7",
     "s07_find", "prior KL     2.690 nats"),
    ("The rescaled model's mean pixel is 0.2832 against 0.2865", "s08_fix",
     "rescaled: mean pixel 0.2832 against 0.2865; class gap 0.245, worst shirt +0.120"),
    ("0.229 against 0.155", "s08_fix", "loss 0.2292"),
    ("0.229 against 0.155", "s08_fix", "loss 0.1554"),
    ("a mean pixel of 0.281, 0.006 below the test images, and a class gap of 0.172", "s09_flow",
     "mean pixel 0.2808 against 0.2865; class gap 0.172"),
    ("its class gap, 0.216", "s10_acceptance_run", "brightness 0.032 FAIL  classes 0.216 FAIL"),
    ("at 0.17 to 0.25 against a limit of 0.08", "s10_acceptance_run", "classes 0.172 FAIL"),
    ("draws shirts 21.7\\,\\% of the time against 9.7\\,\\%", "s11_cannot",
     "shirt           0.097  0.389          0.217  0.092"),
    ("sandals 17.6\\,\\% against 10.4\\,\\%", "s11_cannot", "sandal          0.104  0.943          0.176  0.523"),
    ("3.6 and 4.8\\,\\% against 9.8", "s11_cannot", "trouser         0.098  0.977          0.036  0.639"),
    ("3.6 and 4.8\\,\\% against 9.8", "s11_cannot", "boot            0.098  0.907          0.048  0.375"),
    ("26.8\\,\\% of samples against 73.2\\,\\%", "s11_cannot", " 0.732 "),
    ("26.8\\,\\% of samples against 73.2\\,\\%", "s11_cannot", " 0.268\n"),
    ("bags at 94.9\\,\\%", "s11_cannot", "bag             0.102  0.949          0.123  0.496"),
    ("6.5 and 1.7\\,\\%", "s11_cannot", "coat            0.090  0.399          0.059  0.017"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return list(csv.DictReader((FIG / name).open()))


def test_snr_caption():
    r = rows("snr.csv")
    assert round(float(r[-1]["copied"]), 2) == -0.56 and round(float(r[-1]["rescaled"]), 2) == -10.80
    assert round(float(r[-1]["mutant"]), 2) == -4.61 and r[0]["rescaled"] == r[0]["mutant"]
    assert min(float(x["copied"]) for x in r) == float(r[-1]["copied"])


def test_brightness_caption():
    r = rows("brightness.csv")
    peak = {k: float(max(r, key=lambda x: float(x[k]))["centre"]) for k in ("test", "copied")}
    assert peak["copied"] > 0.4 > peak["test"]
    mean = {k: sum(float(x["centre"]) * float(x[k]) for x in r) for k in ("test", "mutant", "rescaled")}
    assert 0.02 <= mean["mutant"] - mean["test"] <= 0.04  # about one bin of 0.025
    assert abs(mean["rescaled"] - mean["test"]) < 0.01
