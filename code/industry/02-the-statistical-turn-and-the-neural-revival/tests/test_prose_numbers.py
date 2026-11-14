"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Steps 3-5 and 7 read hand-typed tables and are exact everywhere; steps 1, 2 and 6 fit scikit-learn models, exact on
this machine (reference)."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("best entry in the ImageNet challenge got 28 images in 100 wrong", "s03_ilsvrc", "2010: top-5 error 28.19%"),
    ("2014 and 2015 cut the error by more than 40\\,\\% each", "s03_ilsvrc", "2015: top-5 error  3.57%  x0.54"),
    ("It is the largest in points, 9.35", "s03_ilsvrc", "2012: top-5 error 16.42%  x0.64"),
    ("from 25.77\\,\\% to 37.50\\,\\%", "s04_mixed", "2012: error 37.50%  <- worse than the year before"),
    ("fell by a factor of 12.5 in seven years and halved every 1.73 years", "s05_fixed",
     "28.19% in 2010, 2.25% in 2017, x12.5; halves every 1.73 years"),
    ("the halving time only to 1.75 years", "s05_fixed", "with outside data : 28.19% in 2010, 2.25% in 2017, x12.5; halves every 1.75 years"),
    ("reported a BLEU score of 34.8", "s07_spread", "34.8 vs  33.3 phrase-based SMT     BLEU"),
    ("``by an average of 60\\%''", "s07_spread", "errors (old = 100), 60% less"),
]
REFERENCE = [
    ("40.8\\,\\% against 61.0\\,\\%", "s01_rules_vs_data", "logistic regression on   10 examples: 40.8%"),
    ("By 50 examples it is at 86.6\\,\\%, and at 1\\,000 it gets 96.4\\,\\% right", "s01_rules_vs_data",
     "logistic regression on 1000 examples: 96.4%"),
    ("the statistics cross it at 23 examples", "s02_curve", "statistics first ahead at n = 23"),
    ("from 3.64\\,\\% to 0.13\\,\\%", "s06_topk", "top-5 error  0.13%"),
]


def check(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    check(phrase, step, printed)


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", REFERENCE)
def test_reference_claim(phrase, step, printed):
    check(phrase, step, printed)


def test_hand_typed_figures():
    assert round(0.0364 * 797) == 29 and round(0.0013 * 797) == 1 and "from 29 of the 797 images to one" in TEX
    assert round(0.26172 - 0.16422, 4) == 0.0975 and "9.75 points" in TEX
