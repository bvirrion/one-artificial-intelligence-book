"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/05-inside-autograd.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/05-inside-autograd"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("Version 0, no error, and a gradient of 103 where 3 is right", "s07_data_bypass", "data   y  11.0  version 0  dy/dw [103.0"),
    ("The second case is 34 times too big", "s07_data_bypass", "dy/dw [618.0, 636.0]  true [18.0, 36.0]"),
    ("scores 81\\,\\% on the training set", "s10_detach_wrong", "train acc 0.811"),
    ("\\texttt{gradcheck} accepts the square and rejects", "s13_custom_function", "gradcheck StraightThrough: False"),
    ("the true gradient is 0", "s13_custom_function", "true grad of round: [0.0]"),
    ("\\texttt{zero\\_grad} sets \\texttt{None}", "s04_accumulate", "after zero_grad: None"),
    ("It is zero everywhere, and the layer never moves", "s16_hook_left", "its largest entry: 0.0"),
    ("Eight new nodes per step", "s15_leak", "graph nodes  32004"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_anomaly_factor():
    assert "a factor of about 3" in TEX
    m = re.search(r"ratio ([\d.]+)", out("s08_anomaly"))
    assert 1.5 < float(m[1]) < 6


def test_leak_output_and_chart():
    assert "about 500\\,MiB into a few" in TEX and "about 130\\,KB per step" in TEX
    m = re.findall(r"memory grew\s+([\d.]+) MiB", out("s15_leak"))
    assert float(m[0]) < 30 and 350 < float(m[1]) < 700
    rows = list(csv.DictReader((FIG / "measured_rss.csv").open()))
    slope = (float(rows[-1]["leak"]) - float(rows[5]["leak"])) * 2**20 / (int(rows[-1]["step"]) - int(rows[5]["step"]))
    assert 80_000 < slope < 180_000
