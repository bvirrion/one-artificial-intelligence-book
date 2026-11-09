"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "17-cnn-architectures-and-residual-connections"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the losses at the end are 0.345, 0.391 and 1.000", "s03_plain", "plain 44 layers  last 100 steps 0.905  all training images 1.000"),
    ("the losses at the end are 0.345, 0.391 and 1.000", "s03_plain", "plain 20 layers  last 100 steps 0.401  all training images 0.391"),
    ("the three end at 0.342, 0.289 and 0.301", "s07_residual", "residual 20 layers  last 100 steps 0.289  all training images 0.289"),
    ("the three end at 0.342, 0.289 and 0.301", "s07_residual", "residual 44 layers  last 100 steps 0.301  all training images 0.301"),
    ("Three quarters of \\texttt{small\\_cnn} is its last layer", "s01_vgg", "20490 parameters, 15690 of them in the last layer"),
    ("as one $5\\times5$ does, with 28\\,\\% fewer weights", "s01_vgg", "two 3x3    field 5   parameters  18432"),
    ("three see 7 pixels with 45\\,\\% fewer", "s01_vgg", "three 3x3  field 7   parameters  27648"),
    ("The averaging head has 330 parameters to the flattening head's 15\\,690", "s02_head",
     "mean of each map    5130 parameters, head   330   28x28: runs   36x36: runs   64x64: runs"),
    ("Over its first 100 steps the 44-layer network averages 2.04, against 1.14 at 8 layers", "s03_plain",
     "mean loss by 100 steps 2.04"),
    ("Over its first 100 steps the 44-layer network averages 2.04, against 1.14 at 8 layers", "s03_plain",
     "mean loss by 100 steps 1.14"),
    ("The two networks give the same outputs to the last bit, and the same training loss, 0.345", "s04_identity",
     "outputs differ by at most 0.0e+00"),
    ("the same training loss, 0.345", "s04_identity", "training loss: 8 layers 0.345, 20 built 0.345"),
    ("The first block of the second stage halves the side: 7 against 14", "s05_skip_crash",
     "The size of tensor a (7) must match the size of tensor b (14) at non-singleton dimension 3"),
    ("Two blocks change the shape and carry a projection", "s06_projection",
     "block  8 -> 16 channels: output (64, 16, 7, 7), shortcut Sequential"),
    ("test accuracies of 85.0, 86.8 and 86.4\\,\\%", "s07_residual", "all training images 0.342  test accuracy 0.850"),
    ("test accuracies of 85.0, 86.8 and 86.4\\,\\%", "s07_residual", "all training images 0.301  test accuracy 0.864"),
    ("the plain network's first block gets the largest, 1.985, five times its last", "s08_gradients",
     "plain    start 1.985 1.523 1.000 0.797 0.706 0.531 0.482 0.443 0.406"),
    ("the residual network's runs from 1.276 down to about 0.5", "s08_gradients",
     "residual start 1.276 1.007 0.552 0.576 0.565 0.461 0.653 0.612 0.534"),
    ("Plain blocks move their input by 114 to 123\\,\\% of its size; residual blocks by 64 to 112\\,\\%", "s09_start",
     "plain    1.17 1.23 1.18 1.14 1.16 1.15 1.15"),
    ("residual blocks by 64 to 112\\,\\%", "s09_start", "residual 1.12 0.78 0.65 0.79 0.64 0.79 0.65"),
    ("Deleting one block of the plain network leaves 9.9 to 30.9\\,\\% accuracy", "s10_drop",
     "plain    test accuracy 0.838; one block dropped: 0.100 0.099 0.309 0.104 0.101 0.143 0.152"),
    ("deleting one block of the residual network leaves 74.2 to 86.1\\,\\%, against 86.9\\,\\% whole", "s10_drop",
     "residual test accuracy 0.869; one block dropped: 0.742 0.820 0.844 0.824 0.819 0.822 0.861"),
    ("86.9 against 86.8\\,\\%", "s07_residual", "residual 20 layers  last 100 steps 0.289  all training images 0.289  test accuracy 0.868"),
    ("\\texttt{small\\_cnn} 84.2\\,\\%, ResNet-8 87.1\\,\\%, ResNet-20 88.7\\,\\%", "s11_small_resnet",
     "ResNet-20  272186 parameters  test accuracy 0.887"),
    ("\\texttt{small\\_cnn} 84.2\\,\\%", "s11_small_resnet", "small_cnn   20490 parameters  test accuracy 0.842"),
    ("ResNet-8 87.1\\,\\%", "s11_small_resnet", "ResNet-8    77754 parameters  test accuracy 0.871"),
    ("With $n=1$ it has 8 weight layers and 77\\,754 parameters; with $n=3$, 20 layers and 272\\,186", "s11_small_resnet",
     "ResNet-20  272186 parameters"),
    ("which scored 85.8\\,\\% in \\cref{ch:dl:convolutions} with a constant rate", "s11_small_resnet", "small_cnn"),
    ("stays at $\\ln 10 = 2.303$ with PyTorch's default start at both rates", "s12_no_norm",
     "no norm, plain     8 layers, default start, lr 0.1:  last 100 steps 2.307"),
    ("trains to 0.438 from a Kaiming start", "s12_no_norm",
     "no norm, plain     8 layers, Kaiming start, lr 0.01:  last 100 steps 0.438"),
    ("At 44 layers it stays at 2.303 even from a Kaiming start", "s12_no_norm",
     "no norm, plain    44 layers, Kaiming start, lr 0.01:  last 100 steps 2.303"),
    ("The residual networks train from the default start: 0.702 and 0.815", "s12_no_norm",
     "no norm, residual 44 layers, default start, lr 0.01:  last 100 steps 0.815"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert round(100 * (1 - 18432 / 25600)) == 28 and round(100 * (1 - 27648 / 50176)) == 45
    assert round(15690 / 20490, 2) == 0.77
    assert round(1.985 / 0.406) == 5
    drops_plain = [0.100, 0.099, 0.309, 0.104, 0.101, 0.143, 0.152]
    drops_res = [0.742, 0.820, 0.844, 0.824, 0.819, 0.822, 0.861]
    assert "The residual network loses 5 points on average, and 12.7 at worst" in TEX
    assert round(100 * (0.869 - sum(drops_res) / 7)) == 5 and round(100 * (0.869 - min(drops_res)), 1) == 12.7
    assert min(drops_plain) == 0.099 and max(drops_plain) == 0.309
    assert "4.5 points for ten times the minutes" in TEX and round(100 * (0.887 - 0.842), 1) == 4.5
    secs = [int(v) for v in re.findall(r"(\d+) s on this laptop", out("s11_small_resnet"))]
    assert "for 4 and 10 times the time" in TEX and [round(s / secs[0]) for s in secs[1:]] == [4, 10]


def test_figure_data_matches_the_steps():
    with (FIG / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 15 and rows[0]["plain44"] == "2.04" and rows[-1]["residual20"] == "0.29"
    assert [r["plain8"] for r in rows][-1] == "0.33" and [r["residual44"] for r in rows][-1] == "0.30"
    with (FIG / "grads.csv").open() as f:
        grads = list(csv.DictReader(f))
    assert [g["plain_start"] for g in grads] == "1.985 1.523 1.000 0.797 0.706 0.531 0.482 0.443 0.406".split()
    assert [g["residual_end"] for g in grads] == "0.121 0.106 0.088 0.183 0.148 0.138 0.228 0.176 0.127".split()
