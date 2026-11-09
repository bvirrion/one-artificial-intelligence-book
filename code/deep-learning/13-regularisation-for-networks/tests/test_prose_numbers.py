"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
import statistics
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/deep-learning/13-regularisation-for-networks.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/deep-learning/13-regularisation-for-networks"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("gets 98\\,\\% of them right and 79\\,\\% of new ones", "s01_overfit", "epoch 50  train acc 0.982 loss 0.062   test acc 0.790"),
    ("the test loss is lowest at epoch 10 and then climbs to 1.09", "s01_overfit", "epoch 10  train acc 0.887 loss 0.341   test acc 0.776 loss 0.631"),
    ("the test loss is lowest at epoch 10 and then climbs to 1.09", "s01_overfit", "test acc 0.790 loss 1.090"),
    ("79.8\\,\\% with a spread of 0.6 points, and a test loss of 1.009 with a spread of 0.066", "s01_overfit",
     "no regulariser   train acc 0.991  test acc 0.798 +- 0.006  test loss 1.009 +- 0.066"),
    ("Half the values are kept, each doubled", "s02_dropout", "kept fraction 0.5010   values kept [0.0, 2.0]"),
    ("The difference from PyTorch's layer is exactly 0", "s02_dropout", "largest difference from nn.Dropout 0.0"),
    ("At 0.5 the accuracy rises from 79.8 to 80.4\\,\\% and its spread falls to 0.2 points. The test loss falls from 1.009 to 0.699",
     "s03_dropout_effect", "dropout 0.5      train acc 0.968  test acc 0.804 +- 0.002  test loss 0.699 +- 0.012"),
    ("At 0.8 the network no longer fits its training set, 86\\,\\%, and the test accuracy falls to 77.1\\,\\%", "s03_dropout_effect",
     "dropout 0.8      train acc 0.862  test acc 0.771"),
    ("it falls further, to 0.619", "s03_dropout_effect", "test loss 0.619"),
    ("The same weights score 77.8, 77.4 and 77.8\\,\\%. In evaluation mode, 80.3\\,\\%", "s04_left_on",
     "evaluation 1: test acc 0.774"),
    ("The same weights score 77.8, 77.4 and 77.8\\,\\%. In evaluation mode, 80.3\\,\\%", "s04_left_on",
     "in evaluation mode:               test acc 0.803"),
    ("The accuracy looks fine, 79.9\\,\\%. The test loss is 2.004", "s05_no_rescale", "test acc 0.799 +- 0.003  test loss 2.004"),
    ("One masked pass scores 77.7\\,\\%", "s06_ensemble", "one masked pass      test acc 0.777"),
    ("The mean of 100 matches the evaluation pass on accuracy, 80.3\\,\\%, and beats it on loss, 0.576 against 0.688", "s06_ensemble",
     "mean of 100 masks    test acc 0.803  test loss 0.576"),
    ("The mean of 100 matches the evaluation pass on accuracy, 80.3\\,\\%, and beats it on loss, 0.576 against 0.688", "s06_ensemble",
     "evaluation pass      test acc 0.803  test loss 0.688"),
    ("Shifts lower the test accuracy from 79.8 to 78.2\\,\\%, and lower the test loss from 1.009 to 0.635", "s07_augment_effect",
     "shift            train acc 0.871  test acc 0.782 +- 0.012  test loss 0.635"),
    ("On the clean test set the plain model wins, 79.0 to 78.3\\,\\%", "s08_shifted_test",
     "trained with no augmentation  clean test acc 0.790   shifted test acc 0.585"),
    ("On the clean test set the plain model wins, 79.0 to 78.3\\,\\%", "s08_shifted_test",
     "trained with shift            clean test acc 0.783   shifted test acc 0.762"),
    ("Turning costs 1.3 to 2.7 points", "s09_six_nine", "half turned     seed 1  test acc 0.972"),
    ("Turning costs 1.3 to 2.7 points", "s09_six_nine", "no augmentation seed 0  test acc 0.987"),
    ("The accuracy stays at 79.5 to 79.7\\,\\%, the same as without. The test loss falls to 0.705 and 0.657", "s10_mixup",
     "mixup 0.2        train acc 0.984  test acc 0.797 +- 0.004  test loss 0.705"),
    ("The accuracy stays at 79.5 to 79.7\\,\\%, the same as without. The test loss falls to 0.705 and 0.657", "s10_mixup",
     "mixup 1.0        train acc 0.979  test acc 0.795 +- 0.005  test loss 0.657"),
    ("it is lowest, 0.5003, at a gap of 4.511", "s11_smoothing", "gap  4.511   hard target 0.0943   smoothed 0.5003   by hand 0.5003"),
    ("At 0.1, the accuracy rises from 79.8 to 80.6\\,\\%, with a spread of 0.1 points", "s12_smoothing_effect",
     "smoothing 0.1    train acc 0.999  test acc 0.806 +- 0.001"),
    ("The mean confidence falls from 0.933 to 0.762, and the calibration error from 0.135 to 0.047", "s12_smoothing_effect",
     "mean confidence 0.762  expected calibration error 0.047"),
    ("The mean confidence falls from 0.933 to 0.762, and the calibration error from 0.135 to 0.047", "s12_smoothing_effect",
     "mean confidence 0.933  expected calibration error 0.135"),
    ("the error is back to 0.137", "s12_smoothing_effect", "mean confidence 0.671  expected calibration error 0.137"),
    ("67\\,\\% confident, 81\\,\\% right", "s12_smoothing_effect", "smoothing 0.2    train acc 0.999  test acc 0.808"),
    ("The runs stop between epochs 13 and 21", "s13_early_stop", "stopped after epochs [13, 21, 20, 18, 14]"),
    ("the test loss is 0.596, the lowest so far, at the baseline's accuracy of 79.7\\,\\%", "s13_early_stop",
     "best restored    train acc 0.918  test acc 0.797 +- 0.006  test loss 0.596 +- 0.008"),
    ("The last weights are worse on both, and spread wider", "s13_early_stop",
     "last weights     train acc 0.932  test acc 0.792 +- 0.011  test loss 0.663 +- 0.044"),
    ("the reported score is 81.5\\,\\% against 80.5\\,\\%", "s14_stop_on_test",
     "epoch chosen on 1,000 test   reported on 1,000 test  0.8150   fresh 0.8154"),
    ("On fresh images the two choices score 81.5 and 81.8\\,\\%", "s14_stop_on_test",
     "epoch chosen on validation   reported on 1,000 test  0.8054   fresh 0.8177"),
    ("the false gain shrinks to 0.2 points", "s14_stop_on_test", "reported on 10,000 test 0.8048"),
    ("the false gain shrinks to 0.2 points", "s14_stop_on_test", "reported on 10,000 test 0.8066"),
    ("The largest gap is 0.16 to 0.23", "s15_quadratic", "largest gap 0.230"),
    ("The largest gap is 0.16 to 0.23", "s15_quadratic", "largest gap 0.160"),
    ("after 1\\,000 steps every one is far above $\\nu$ and the two agree to 0.02", "s15_quadratic",
     "kappa    10   1000 steps  nu = 1/(eta t) =    0.020   largest gap 0.020   directions off by more than 0.05:  0 of 50"),
    ("Dropout and smoothing together reach 80.6\\,\\% with a test loss of 0.638", "s16_together",
     "drop+smooth      train acc 0.975  test acc 0.806 +- 0.001  test loss 0.638"),
    ("Adding early stopping costs half a point of accuracy and lowers the loss a little more", "s16_together",
     "drop+smooth+stop train acc 0.919  test acc 0.801 +- 0.005  test loss 0.624"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def seeds():
    rows = {}
    with (FIG / "compare.csv").open() as f:
        for row in csv.DictReader(f):
            rows.setdefault(row["cure"], []).append((float(row["test_acc"]), float(row["test_loss"])))
    return rows


def test_derived_numbers():
    assert "269\\,322 weights" in TEX and 784 * 256 + 256 + 256 * 256 + 256 + 256 * 10 + 10 == 269322
    assert "$0.006\\sqrt{2/5} \\approx 0.004$" in TEX and round(0.006 * math.sqrt(2 / 5), 3) == 0.004
    assert "nearly five times the baseline's spread" in TEX and 4.5 < (1.009 - 0.699) / 0.066 < 5
    assert "three times the 0.699" in TEX and 2.8 < 2.004 / 0.699 < 3
    assert "wins by 18 points" in TEX and round(0.762 - 0.585, 2) == 0.18
    assert "by two points on average over three seeds" in TEX
    assert round(statistics.mean([0.987 - 0.960, 0.985 - 0.972, 0.982 - 0.962]), 3) == 0.02
    assert "worth 0.07 of loss" in TEX and round(0.663 - 0.596, 2) == 0.07
    assert "in a third of the epochs" in TEX and round(statistics.mean([13, 21, 20, 18, 14]) / 50, 2) == 0.34
    assert "0.91 on the label" in TEX and 1 - 0.1 + 0.1 / 10 == pytest.approx(0.91)
    assert "differ by up to about 0.2 near $x_j = 2.5$" in TEX
    gap = max(1 - math.exp(-x / 1000) - (x / 1000) / (1 + x / 1000) for x in range(1, 20001))
    assert round(gap, 2) == 0.2


def test_ledger_of_the_together_section():
    """The last section: dropout and smoothing gain 0.6 and 0.7 points, two to three standard errors; every cure lowers
    the loss by 0.29 to 0.41, more than four times the spread of no cure; shift is lower on accuracy."""
    assert "0.6 and 0.7 points for dropout and smoothing, are two to three standard errors" in TEX
    assert "by between 0.29 and 0.41, more than four times the baseline's spread" in TEX
    rows = seeds()
    base_acc, base_loss = zip(*rows["none"], strict=True)

    def ratio(cure, column):
        values = [r[column] for r in rows[cure]]
        base = (base_acc, base_loss)[column]
        error = math.sqrt(statistics.variance(values) / 5 + statistics.variance(base) / 5)
        return (statistics.mean(values) - statistics.mean(base)) / error, statistics.mean(values) - statistics.mean(base)

    assert 2 < ratio("dropout 0.5", 0)[0] < 3 and 2 < ratio("smoothing 0.1", 0)[0] < 3
    assert round(ratio("dropout 0.5", 0)[1], 3) == 0.006 and round(ratio("smoothing 0.1", 0)[1], 3) == 0.007
    assert ratio("shift", 0)[1] < 0
    drops = [-ratio(cure, 1)[1] for cure in rows if cure != "none"]
    assert round(min(drops), 2) == 0.29 and round(max(drops), 2) == 0.41
    assert min(drops) / statistics.stdev(base_loss) > 4


def test_figure_data_matches_the_steps():
    """compare.csv holds the same runs as the steps: its means are the printed ones."""
    rows = seeds()
    for cure, acc, loss in (("none", 0.798, 1.009), ("dropout 0.5", 0.804, 0.699), ("shift", 0.782, 0.635),
                            ("mixup 1.0", 0.795, 0.657), ("smoothing 0.1", 0.806, 0.722),
                            ("early stopping", 0.797, 0.596), ("all three", 0.801, 0.624)):
        assert round(statistics.mean(r[0] for r in rows[cure]), 3) == acc
        assert round(statistics.mean(r[1] for r in rows[cure]), 3) == loss
    with (FIG / "confidence.csv").open() as f:
        shares = list(csv.DictReader(f))
    assert sum(float(r["none"]) for r in shares[:-1]) == pytest.approx(1, abs=1e-3)
    assert float(shares[-2]["none"]) > 0.7 and float(shares[-2]["smoothing_0.1"]) < 0.2
