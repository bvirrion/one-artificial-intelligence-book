"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "17-discrete-diffusion"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("level 8 with probability 0.102", "s01_matrix", "t = 60: P(level 8) 0.102"),
    ("0.046 and 0.954 after 60 steps", "s01_matrix", "t = 60: P(level 8) 0.046, P(level 0) 0.000, mask 0.954"),
    ("after 60 steps the probabilities sum to 0.046", "s01_matrix", "mask 0.000, total 0.046"),
    ("so each row sums to 0.95", "s01_matrix", "leaky: rows sum to 0.95 .. 0.95"),
    ("agree with the products to $10^{-15}$", "s02_closed_form", "worst gap 2.2e-15"),
    ("falls from 1.76 to 1.41 nats per pixel", "s03_digits", "per 250 steps: 1.761 1.466 1.424 1.411"),
    ("the bound is 2.049 bits per pixel, with a standard error of 0.006", "s04_bound",
     "test digits: bound 2.049 +- 0.006 bits per pixel"),
    ("uniform noise bounds the test digits at 2.084 bits per pixel", "s05_uniform",
     "test digits: bound 2.084 +- 0.009 bits per pixel"),
    ("falls from 5.34 to 5.10 nats per token", "s06_text", "per 250 steps: 5.34 5.24 5.26 5.19 5.16 5.10"),
    ("2.019 against 3.660", "s07_text_bound", "7.273 +- 0.014 bits per token, 3.660 per character"),
    ("2.019 against 3.660", "s07_text_bound", "4.012 bits per token, 2.019 per character"),
    ("the better bound, 3.075 bits per character against 3.660", "s08_unweighted",
     "mask-predict loss 6.550 bits per masked token, bound 3.075 per character"),
    ("For the other masked model the two numbers differ by 0.07", "s08_unweighted",
     "mask-predict loss 7.338 bits per masked token, bound 3.660 per character"),
    ("Held-out text scores 0.941", "s09_schedules", "held-out text:      0.941"),
    ("Two steps, 32 tokens a step, give 0.184; 8 give 0.294; 32 and 128 give 0.321 and 0.326", "s09_schedules",
     "  2 unmasking steps: 0.184"),
    ("Two steps, 32 tokens a step, give 0.184; 8 give 0.294; 32 and 128 give 0.321 and 0.326", "s09_schedules",
     "128 unmasking steps: 0.326"),
    ("In 2 steps a quarter of the names are mixed, in 16 steps 3.5\\,\\%", "s10_parallel",
     " 2 steps: Los Angeles 0.375, Los York 0.127, New Angeles 0.121, New York 0.376"),
    ("In 2 steps a quarter of the names are mixed, in 16 steps 3.5\\,\\%", "s10_parallel",
     "16 steps: Los Angeles 0.484, Los York 0.017, New Angeles 0.018, New York 0.481"),
    ("The same loss to six decimals", "s11_lab", "this chapter's 1.436131, lab.maskdiff's 1.436131"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return list(csv.DictReader((FIG / name).open()))


def test_marginals_caption():
    r = rows("marginals.csv")
    assert float(r[60]["u_keep"]) > 1 / 17 and round(float(r[60]["a_keep"]), 3) == 0.046


def test_bpc_caption():
    r = rows("bpc.csv")
    assert round(float(r[0]["ar"]), 2) == 3.17 and round(float(r[-1]["ar"]), 2) == 2.03
    assert round(float(r[0]["masked"]), 2) == 3.88 and round(float(r[-1]["masked"]), 2) == 3.69
    assert round(float(r[0]["masked"]) - float(r[0]["ar"]), 1) == 0.7
    assert round(float(r[-1]["masked"]) - float(r[-1]["ar"]), 1) == 1.7
