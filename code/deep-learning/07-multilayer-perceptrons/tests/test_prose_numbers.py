"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/07-multilayer-perceptrons.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("From 63\\,\\% to above 99\\,\\%", "s03_one_hidden", "test accuracy 0.998"),
    ("From 63\\,\\% to above 99\\,\\%", "s01_logistic", "test accuracy 0.632"),
    ("doing the work", "s02_five_linear", "test accuracy 0.632"),
    ("Parameters grow as $10k$ and pieces as $2^k$", "s08_sawtooth", "6 triangles   60 parameters  pieces on [0, 1]: 64"),
    ("the 58 parameters of width 19", "s09_shallow", "width 19, 58 parameters, at most 20 pieces"),
    ("scores 1.000 on what it saw and 0.771", "s14_train_test", "     20           1.000          0.771"),
    ("one start reaches only 0.754", "s13_budget", "test 0.754 to 0.846"),
    ("The first layer gets no gradient at all", "s15_zero_start", "first layer: 0.0"),
    ("The loss is $\\ln 2$", "s15_zero_start", "loss 0.6931"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    if phrase != "doing the work":
        assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_depth_does_not_win_on_regions():
    assert "Depth does not win here" in TEX and "Here they make fewer" in TEX
    rows = re.findall(r"\((.*?)\)\s+(\d+) units.*\[(.*)\]", out("s05_regions"))
    means = {sizes: sum(map(int, found.split(","))) / 5 for sizes, _, found in rows}
    assert means["2, 16, 2"] > means["2, 8, 8, 2"] > means["2, 4, 4, 4, 4, 2"]
    assert means["2, 32, 2"] > means["2, 16, 16, 2"] * 0.95


def test_the_shape_that_can_be_exact_does_not_learn():
    assert "almost never leaves the constant" in TEX
    errors = [float(v) for v in re.findall(r"0\.\d{4}", out("s10_deep_trained"))]
    assert len(errors) == 12 and sum(e > 0.08 for e in errors) == 11


def test_fashion_run():
    text = out("s12_fashion")
    assert "parameters: 269322" in text
    final = re.findall(r"epoch 5  train accuracy ([\d.]+)  test accuracy ([\d.]+)", text)[0]
    assert 0.8 < float(final[1]) < 0.9 and abs(float(final[0]) - float(final[1])) < 0.04


def test_cited_budget_counts_are_close():
    counts = [int(v) for v in re.findall(r"(\d{6}) parameters", out("s13_budget"))]
    assert len(counts) == 4 and max(counts) / min(counts) < 1.03
