"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/10-normalisation.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the answer is 8, 3 or 9", "s05_batch_mates", "[8, 3, 9, 9, 3, 8, 9, 9, 9, 8]"),
    ("In eval mode it is 9 every time", "s05_batch_mates", "[9, 9, 9, 9, 9, 9, 9, 9, 9, 9]"),
    ("the plain network is \\texttt{nan} by epoch 3", "s01_deep_bn", "epoch 3  last batch loss nan"),
    ("ends at 62\\,\\% against 57\\,\\%", "s01_deep_bn", "test accuracy 0.622"),
    ("ends at 62\\,\\% against 57\\,\\%", "s01_deep_bn", "test accuracy 0.568"),
    ("agree to rounding", "s02_batchnorm", "2.4e-07"),
    ("within 0.16 of 3", "s04_running", "running mean 2.846"),
    ("ends near 4.18", "s04_running", "running var 4.182"),
    ("one big shuffled batch scores 98.2\\,\\%", "s06_forgot_eval", "train mode  batches of 397, shuffled  test accuracy 0.982"),
    ("score 16.9\\,\\%", "s06_forgot_eval", "by class  test accuracy 0.169"),
    ("Eval mode gives 98.7\\,\\%", "s06_forgot_eval", "eval  mode  batches of  16, by class  test accuracy 0.987"),
    ("costs a point", "s07_pollute", "under no_grad: 0.977"),
    ("take it to 49.1\\,\\%", "s07_pollute", "in training mode: 0.491"),
    ("It fails in training mode", "s08_property", "training mode: True"),
    ("passes in eval mode", "s08_property", "eval mode:     False"),
    ("the same output alone and in a batch, exactly", "s09_layernorm", "same output: True"),
    ("reaches 46 and 53\\,\\%", "s10_sweep", "batch   2  batch 0.460 0.526"),
    ("the other two 54 to 67\\,\\%", "s10_sweep", "layer 0.658 0.543  group 0.672 0.587"),
    ("training loss stays at 2.302", "s11_sorted", "loss 2.302, accuracy 0.149"),
    ("1.28 and 1.39 against 1.22", "s12_noise", "seed 0: 1.281 0.140   seed 1: 1.385 0.134"),
    ("1.28 and 1.39 against 1.22", "s12_noise", "seed 0: 1.215 0.542   seed 1: 1.224 0.567"),
    ("scores 14\\,\\% at test", "s12_noise", "1.281 0.140"),
    ("varies by 1.4", "s13_predictive", "median range of the loss 1.400"),
    ("five times its own size", "s13_predictive", "relative change of the gradient 5.404"),
    ("0.12 and 1.3", "s13_predictive", "median range of the loss 0.120, median relative change of the gradient 1.338"),
    ("up to 9 points", "s14_placement", "0.832 0.741"),
    ("saves 256 parameters", "s14_placement", "118538 parameters"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_bias_saving_is_256():
    assert 118794 - 118538 == 256 and "118794 parameters" in out("s14_placement")
