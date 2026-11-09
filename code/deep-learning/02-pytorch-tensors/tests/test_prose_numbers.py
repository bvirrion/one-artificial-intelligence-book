"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/02-pytorch-tensors.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("The file is 4\\,MB", "s05_save_slice", "slice:         4001499 bytes"),
    ("a file of 1.5\\,KB", "s05_save_slice", "slice.clone(): 1563 bytes"),
    ("4\\,001\\,499 bytes for 40 bytes of numbers, and 1\\,563", "s05_save_slice", "for 40 bytes of numbers"),
    ("close to the 0.3056 printed", "s02_augment_bug", "after epoch 1 std 0.3056"),
    ("\\sqrt{0.2884^2 + 0.1^2} = 0.3052", "s02_augment_bug", "before        std 0.2884"),
    ("gives 100\\,958", "s06_digits", "= 100958.343750"),
    ("Ten billion parameters", "s11_devices", "10,001,100,010 parameters"),
    ("Sizing a model of 37\\,GiB", "s11_devices", "37.3 GiB if real"),
    ("A boolean takes a whole byte", "s07_dtype_table", "bool bytes 1"),
    ("what \\texttt{cuda} gets on this build", "s11_devices", "Torch not compiled with CUDA enabled"),
    ("it keeps 20\\,MiB of activations", "s13_memory", "activations kept 20.0 MiB"),
    ("Under \\texttt{no\\_grad} a forward pass keeps nothing", "s13_memory", "activations kept 0.0 MiB"),
    ("\\texttt{torch.float64} (Double in the message)", "s03_defaults", "got Double and Float"),
    ("prints \\texttt{False}", "s10_contiguous", "shares with batch: False"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def test_scrambled_training_scores():
    assert "loses about 11 points, and the perceptron nothing" in TEX and "about 87\\,\\%" in TEX
    m = re.findall(r"(cnn|mlp) permute \[(.*?)\]  reshape \[(.*?)\]", out("s14_scrambled_training"))
    means = {n: (sum(map(float, a.split(","))) / 3, sum(map(float, b.split(","))) / 3) for n, a, b in m}
    assert round(100 * (means["cnn"][0] - means["cnn"][1])) == 11 and round(100 * means["cnn"][1]) == 87
    assert abs(means["mlp"][0] - means["mlp"][1]) < 0.01


def test_rss_close_to_computed():
    m = re.search(r"([\d.]+) MiB computed, RSS rose by ([\d.]+) MiB", out("s13_memory"))
    assert abs(float(m[1]) - float(m[2])) < 5
