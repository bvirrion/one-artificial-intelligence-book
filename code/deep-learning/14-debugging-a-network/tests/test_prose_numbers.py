"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/14-debugging-a-network.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/14-debugging-a-network"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("The healthy run reaches 80.6\\,\\%", "s15_symptoms", "healthy          2.290  0.0013   0.1922      3    44  0.399  0.806"),
    ("The others range from 4.0\\,\\% to 81.5\\,\\%", "s15_symptoms", "0.040  0.040"),
    ("The others range from 4.0\\,\\% to 81.5\\,\\%", "s15_symptoms", "0.815  0.815"),
    ("The first loss is 2.305, and the loss falls to 0.399 in ten epochs. Three seeds score 80.4 to 80.7\\,\\%",
     "s01_healthy", "first loss 2.305   loss by epoch 1.416"),
    ("Three seeds score 80.4 to 80.7\\,\\%", "s01_healthy", "test accuracy over three seeds: 0.806 0.804 0.807"),
    ("The first loss is 2.290, close to $\\ln 10$. On one batch the loss falls from 2.296 to 0.041 in 50 steps and to 0.0013 in 200",
     "s02_first_rungs", "rung 2  one batch, 200 steps: loss 2.296 -> 0.041 -> 0.0013"),
    ("of norms between 0.19 and 0.36", "s03_gradients", "inp.weight      gradient norm 0.3572"),
    ("of norms between 0.19 and 0.36", "s03_gradients", "blocks.0.weight gradient norm 0.1922"),
    ("are $2\\times10^{-5}$ to $10^{-4}$", "s03_gradients", "lr * gradient / weight 2.1e-05"),
    ("are $2\\times10^{-5}$ to $10^{-4}$", "s03_gradients", "lr * gradient / weight 1.1e-04"),
    ("44 of the 64 labels match the nearest class mean", "s04_batch", "nearest class mean: 44 of 64"),
    ("The training loss rises in epoch 2, ends at 1.005, and the test score is 66.8\\,\\%", "s05_no_zero_grad",
     "loss by epoch 1.990 2.294 1.751 1.391 1.263 1.466 1.380 1.117 1.109 1.005"),
    ("the test score is 66.8\\,\\%", "s05_no_zero_grad", "test    accuracy 0.668, and again 0.668"),
    ("Rung 4 fails: 4 of 64 labels match. The loss stays at $\\ln 10$, and the test score is 4\\,\\%", "s06_shuffled_apart",
     "nearest class mean: 4 of 64"),
    ("the test score is 4\\,\\%", "s06_shuffled_apart", "accuracy 0.040, and again 0.040"),
    ("Rung 1 passes, at 2.301. Rung 2 fails: one batch stops at 1.52", "s07_softmax_twice", "-> 1.629 -> 1.5218"),
    ("Rung 3 shows gradients ten times smaller than healthy. The test score is 71.9\\,\\%", "s07_softmax_twice",
     "inp.weight      gradient norm 0.0366"),
    ("The test score is 71.9\\,\\%", "s07_softmax_twice", "accuracy 0.719, and again 0.719"),
    ("The squeezed run reaches a squared error of 1.07. The other ends at 8.18, close to the variance of the targets, 8.32",
     "s08_shapes", "output (N, 1)  test squared error 8.178   spread of the predictions 0.229"),
    ("the variance of the targets, 8.32", "s08_shapes", "variance of the test targets 8.315"),
    ("The squeezed run reaches a squared error of 1.07", "s08_shapes", "output (N,)    test squared error 1.072"),
    ("Rung 3 lists two weight layers instead of three. The training loss ends at 0.519 and the test score at 78.4\\,\\%",
     "s09_plain_list", "0.532 0.527 0.519\ntest    accuracy 0.784"),
    ("The test score is 80.0\\,\\% and then 79.8\\,\\%", "s10_eval_mode", "test    accuracy 0.800, and again 0.798"),
    ("The cost here is small, 0.6 points", "s10_eval_mode", "accuracy 0.800"),
    ("Rung 1 fails loudly: a first loss of 18.5", "s11_raw_pixels", "rung 1  first loss 18.495"),
    ("And then the run scores 81.5\\,\\%, better than the healthy one", "s11_raw_pixels", "accuracy 0.815, and again 0.815"),
    ("The training loss is the healthy one, 0.397. The test score is 8\\,\\%. Rung 4 matches 2 labels of 64",
     "s12_transposed", "nearest class mean: 2 of 64"),
    ("The test score is 8\\,\\%", "s12_transposed", "0.410 0.394 0.397\ntest    accuracy 0.080"),
    ("Rung 3: the first layer's gradient is exactly 0. Rung 2 stops at 0.050. The test score is 75.1\\,\\%", "s13_detached",
     "inp.weight      gradient norm 0.0000"),
    ("Rung 2 stops at 0.050", "s13_detached", "-> 0.912 -> 0.0501"),
    ("The test score is 75.1\\,\\%", "s13_detached", "accuracy 0.751, and again 0.751"),
    ("The training loss ends at 0.466 and the test score at 76.1\\,\\%", "s14_per_batch",
     "0.462 0.466\ntest    accuracy 0.761, and again 0.761"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert "2.303 for ten classes" in TEX and round(math.log(10), 3) == 2.303
    assert "far above the 6 of 64 that chance would give" in TEX and round(64 / 10) == 6
    assert "$e/(e + 9) = 0.232$" in TEX and round(math.e / (math.e + 9), 3) == 0.232
    assert "That floor, 1.4612" in TEX and round(-math.log(math.e / (math.e + 9)), 4) == 1.4612
    assert "Rung 3 shows gradients about 680 times larger" in TEX and round(242.8946 / 0.3572, -1) == 680
    assert "ten times smaller than healthy" in TEX and 9 < 0.3572 / 0.0366 < 11
    assert "The cost here is small, 0.6 points" in TEX and round(0.806 - 0.800, 3) == 0.006
    assert "a thousand times more than" in TEX and 900 < 4.5e-2 / 3.9e-5 < 1300
    assert "every 20 batches" in TEX and math.cos(math.pi * 20 / 10) == pytest.approx(1)


def test_the_symptom_grid_and_its_reading():
    """The cheap rungs catch six bugs, the full run eight of nine; three only by the run, one only by the rungs."""
    with (FIG / "grid.csv").open() as f:
        rows = list(csv.DictReader(f))
    flag = {(int(r["y"]), int(r["x"])): int(r["flag"]) for r in rows}
    bugs = range(1, 10)
    assert not any(flag[0, x] for x in range(5))
    assert all(any(flag[y, x] for x in range(5)) for y in bugs)
    assert sum(any(flag[y, x] for x in range(4)) for y in bugs) == 6
    assert sum(flag[y, 4] for y in bugs) == 8
    assert sum(flag[y, 4] and not any(flag[y, x] for x in range(4)) for y in bugs) == 3
    assert sum(not flag[y, 4] for y in bugs) == 1
    assert "The four cheap rungs catch six bugs between them" in TEX and "The full run catches eight of the nine" in TEX


def test_the_curves_match_the_outputs():
    with (FIG / "curves.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["healthy"] for r in rows] == [r["no_eval_mode"] for r in rows]
    assert float(rows[-1]["raw_pixels"]) < float(rows[-1]["healthy"])
    assert abs(float(rows[-1]["transposed"]) - float(rows[-1]["healthy"])) < 0.01
    assert "bug 6 lies exactly on the healthy curve, bug 8 nearly does, and bug 7 ends lower" in TEX
