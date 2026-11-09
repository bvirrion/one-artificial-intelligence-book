"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/07-logistic-regression-and-softmax.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("a loss of 0.075 and a test accuracy of 0.970", "s06_scale", "loss 0.0748  test accuracy 0.970"),
    ("the loss is $\\ln 2$", "s02_loss", "loss at zero weights 0.6931"),
    ("An accuracy of 0.965", "s04_descent", "accuracy 0.965"),
    ("from about 1.7 million to 331", "s06_scale", "raw 1673200, scaled 331"),
    ("One column averages 880", "s05_raw", "largest column mean 880.6"),
    ("and another 0.004", "s05_raw", "smallest column mean 0.0038"),
    ("About 96\\,\\% on digits", "s08_softmax", "test accuracy 0.957"),
    ("Chance, then 0.980", "s12_xor", "accuracy 0.980"),
    ("The worst pair is 1 read as 8", "s11_confusion", "worst pair: 1 read as 8"),
    ("a training accuracy of 1.000", "s13_sklearn", "library 1.000"),
    ("a factor of about seventy", "s13_sklearn", "ours 8.3, library 582.7"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_nan_from_the_first_step():
    assert "step    1  loss nan" in (OUT / "s05_raw.txt").read_text(encoding="utf8")


def test_norm_steps_in_the_failure():
    rows = (OUT / "s07_separable.txt").read_text(encoding="utf8").splitlines()[1:]
    norms = [float(r.split("weight norm")[1].split()[0]) for r in rows]
    assert all(0.1 < b - a < 0.75 for a, b in zip(norms, norms[1:], strict=False))
