"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "28-landscapes-and-implicit-bias"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("has gone from 9.66 to 3.4 million", "s09_rescale", "   1000                       1.1e-15        0.010973      3.41049e+06"),
    ("its outputs differ by $10^{-15}$", "s09_rescale", "     10                       8.9e-16"),
    ("3\\,466 parameters, few enough", "s01_path", "3,466 parameters; training loss 0.5350 -> 0.0110"),
    ("the loss falls from 0.535 to 0.011 without a bump", "s01_path", " 1.00          0.0110      0.0249"),
    ("to 0.776 at $\\alpha = 1.5$", "s01_path", " 1.50          0.7762      0.8434"),
    ("a bowl rising to 15.6 at its corners", "s02_slice", "highest 15.5893"),
    ("The two directions are almost orthogonal and as long as the weights", "s02_slice",
     "|d1| / |theta| = 0.990, d1.d2 / (|d1||d2|) = -0.006"),
    ("its lowest point on the grid is the trained network", "s02_slice",
     "loss at the centre 0.0110; lowest on the grid 0.0110 at (-0.0, -0.0)"),
    ("faster along $d_2$ than along $d_1$", "s02_slice", "a =  1.0: loss 2.5830;   b =  1.0: loss 3.3582"),
    ("The Hessian has 505 eigenvalues below $-10^{-6}$", "s03_spectrum", "eigenvalues below -1e-6: 505, above 1e-6: 2450"),
    ("among 2\\,450 positive ones", "s03_spectrum", "above 1e-6: 2450"),
    ("curve upwards by 0.027 and 0.028, close to the mean eigenvalue, 0.033", "s03_spectrum",
     "curvature along d1: d'Hd / |d|^2 = 0.0272"),
    ("0.027 and 0.028", "s03_spectrum", "curvature along d2: d'Hd / |d|^2 = 0.0282"),
    ("the steepest by $-0.039$", "s03_spectrum", "largest eigenvalue 9.656, smallest -0.0386, mean 0.0330"),
    ("100 products match the dense Hessian's 9.6555 to every printed digit", "s04_power",
     "network, 100 products: 9.655514   (dense Hessian 9.655514)"),
    ("On the quadratic, the answer is 5.", "s04_power", "eigenvalues 5, 3, 1 and 0.5: power iteration 5.0000"),
    ("power iteration returns $-6$", "s05_sign", "eigenvalues -6, 4, 1: power iteration -6.0000, top 4.0000"),
    ("At $\\eta = 0.2$ the sharpness climbs from 2.70 to between 9.34 and 9.90", "s06_edge",
     "lr 0.2: 2/lr = 10.0; top eigenvalue at step 0 2.70, after step 1,000 between 9.34 and 9.90"),
    ("at $\\eta = 0.4$ it climbs to between 4.57 and 5.41", "s06_edge",
     "lr 0.4: 2/lr = 5.0; top eigenvalue at step 0 2.70, after step 1,000 between 4.57 and 5.41"),
    ("The loss rose on 591 of the 2\\,999 steps at $\\eta = 0.2$", "s06_edge",
     "loss 0.5350 -> 0.0186; it rose on 591 of 2999 steps"),
    ("and on 1\\,330 at $\\eta = 0.4$, and fell overall, from 0.535 to 0.019 and 0.009", "s06_edge",
     "loss 0.5350 -> 0.0092; it rose on 1330 of 2999 steps"),
    ("fifty steps make 0.00295 and 1\\,670", "s07_diverge", "quadratic, lr 0.7 (lr * top 1.89): |w| after 50 steps 0.00295"),
    ("0.00295 and 1\\,670", "s07_diverge", "quadratic, lr 0.8 (lr * top 2.16): |w| after 50 steps 1.67e+03"),
    ("to a loss of 0.055 in 200 steps", "s07_diverge", "loss after 200 steps 0.05457, hidden units that never fire 2 of 64"),
    ("At $\\eta = 1.5$ the loss is 0.29 with 20 of the 64 hidden units never firing", "s07_diverge",
     "network, lr 1.5 (lr * top 4.05): loss after 200 steps 0.2862, hidden units that never fire 20 of 64"),
    ("at 2.0 it is 4.16 with 58 silent", "s07_diverge", "loss after 200 steps 4.16, hidden units that never fire 58 of 64"),
    ("at 3.0 the loss is $4.5 \\times 10^{120}$", "s07_diverge", "loss after 200 steps 4.459e+120, hidden units that never fire 63"),
    ("from 3.53 to 4.51 at a batch of 16", "s08_batch", "   16      1       35          0.0177             3.53"),
    ("from 8.73 to 9.75 at 1\\,400", "s08_batch", "1,400      0    2,728          0.0200             9.75"),
    ("8.73 to 9.75", "s08_batch", "1,400      1    2,897          0.0200             8.73           0.990"),
    ("The loss is 0.010973 at every $\\alpha$", "s09_rescale", "    0.1                       1.1e-15        0.010973          601.634"),
    ("Its sharpness is 9.66, 343, 34\\,107, 3.4 million, or 602 at $\\alpha = 0.1$", "s09_rescale",
     "    100                       1.0e-15        0.010973            34107"),
    ("9.66, 343", "s09_rescale", "     10                       8.9e-16        0.010973          343.226"),
    ("The relative sharpness is 0.40358 at $\\alpha = 1$ and at $\\alpha = 1\\,000$", "s10_relative",
     "alpha   1000: top eigenvalue  3.4105e+06, relative 0.40358"),
    ("$+0.432$ against $+0.441$", "s10_relative", "top eigenvalue +0.432, relative +0.209, batch size +0.441"),
    ("the relative measure does worse, $+0.209$", "s10_relative", "relative +0.209"),
    ("of norm 0.6384", "s11_min_norm", "pseudo-inverse: residual 1.4e-14, norm 0.6384"),
    ("with a norm of 9.54", "s11_min_norm", "start random: residual 4.1e-15, norm 9.5378, |w - pinv b| 9.5164"),
    ("from a random start it is $9.52$ away from it", "s11_min_norm", "|w - pinv b| 9.5164"),
    ("to $1.3 \\times 10^{-14}$", "s11_min_norm", "|w - pinv b - hidden| 1.3e-14"),
    ("from 10.9 degrees at ten steps to 2.3 at a million", "s12_margin",
     "       10    2.05                10.9260         25.158"),
    ("10.9 degrees at ten steps to 2.3", "s12_margin", "1,000,000   21.46                 2.3448         32.394"),
    ("it climbs to 41 by $10^4$ steps and only then falls, 36.7 and 32.4", "s12_margin",
     "   10,000   11.85                 4.5014         41.459"),
    ("36.7 and 32.4", "s12_margin", "  100,000   16.56                 3.1903         36.730"),
    ("12.7 apart in parameter space", "s13_connect", "two minima: training loss 0.0110 and 0.0129, distance 12.7"),
    ("The barrier falls from 0.331 on the line to 0.085 on the curve", "s13_connect",
     "line : highest training loss 0.3306, lowest test accuracy 0.662"),
    ("the ends sit at 0.011 and 0.013", "s13_connect", "training loss 0.0110 and 0.0129"),
    ("the loss stays below 0.086 and the accuracy above 0.977", "s13_connect",
     "curve: highest training loss 0.0854, lowest test accuracy 0.977"),
    ("The relative measure survives the rescaling to five digits", "s10_relative",
     "alpha      1: top eigenvalue      9.6555, relative 0.40358"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def batch_table():
    rows = [line.replace(",", "").split() for line in out("s08_batch").splitlines()[2:]]
    return [[float(c) for c in r] for r in rows]


def test_the_batch_runs():
    table = batch_table()
    assert len(table) == 12 and all(r[3] <= 0.02 for r in table)
    tops = {b: [r[4] for r in table if r[0] == b] for b in (16, 64, 256, 1400)}
    assert max(tops[16]) < min(tops[64]) and max(tops[64]) < max(tops[256]) < max(tops[1400])
    accuracies = [r[5] for r in table]
    assert min(accuracies) == 0.987 and max(accuracies) == 0.997
    assert round((0.997 - 0.987) * 397) == 4 and "four images of 397 apart" in TEX
    assert [r[5] for r in table if r[0] == 1400] == [0.987, 0.990, 0.987]
    assert "read 0.987, 0.990 and 0.987" in TEX
    assert "a sharpness of 3.5 to 4.5 with 16 images per step, against 8.7 to 9.8" in TEX


def test_the_rank_correlations_and_their_p_value():
    table = batch_table()
    errors = [1 - r[5] for r in table]
    rho, p = spearmanr([r[4] for r in table], errors)
    assert round(rho, 3) == 0.432 and round(p, 2) == 0.16 and "$p \\approx 0.16$" in TEX
    assert round(spearmanr([r[0] for r in table], errors)[0], 3) == 0.441


def test_derived_numbers():
    assert round(3_466 ** 2 / 1e6) == 12 and "12 million entries" in TEX
    assert 1e6 ** 2 * 8 / 1e12 == 8 and "8 terabytes" in TEX
    assert round(2 / 2.70, 2) == 0.74 and "$2/2.70 = 0.74$" in TEX
    assert round(9.655514 - 9.509911, 2) == 0.15 and "fall short by 0.15" in TEX
    assert round(3.41049e6 / 9.65551, -4) == 350_000 and "350\\,000 times larger" in TEX
    assert round(34_107 / 343.226) == 99 and round(3.41049e6 / 34_107) == 100
    assert round(8.3367 / 9.6555, 2) == 0.86 and "8.34/9.66 = 0.86" in TEX
    assert round(591 / 2_999, 2) == 0.20 and round(1_330 / 2_999, 2) == 0.44
    assert "rises on a fifth of the steps at $\\eta = 0.2$ and on almost half" in TEX
    assert round(0.89 ** 50, 5) == 0.00295 and round(1.16 ** 50, -1) == 1_670
    assert round(21.46 - 16.56, 1) == 4.9 and round(16.56 - 11.85, 1) == 4.7
    angles = [10.9260, 7.2653, 5.8769, 4.5014, 3.1903, 2.3448]
    drops = [a - b for a, b in zip(angles[1:], angles[2:], strict=False)]
    assert round(min(drops), 2) == 0.85 and round(max(drops), 1) == 1.4
    assert "falls by 0.85 to 1.4 degrees per decade" in TEX


def table(name):
    with (FIG / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_the_csvs_are_the_outputs():
    path = {round(float(r["alpha"]), 2): r for r in table("path.csv")}
    for line in out("s01_path").splitlines()[3:]:
        alpha, train, test = map(float, line.split())
        assert round(float(path[alpha]["train"]), 4) == train and round(float(path[alpha]["test"]), 4) == test
    trains = [float(r["train"]) for r in table("path.csv")]
    falling = [float(r["train"]) for r in table("path.csv") if 0 <= float(r["alpha"]) <= 1]
    assert falling == sorted(falling, reverse=True) and min(trains) == falling[-1]
    edge = table("edge.csv")
    assert len(edge) == 120 and float(edge[0]["lr02"]) == pytest.approx(2.70, abs=5e-3)
    late = [r for r in edge if int(r["step"]) >= 1_000]
    assert round(min(float(r["lr02"]) for r in late), 2) == 9.34 and round(max(float(r["lr02"]) for r in late), 2) == 9.90
    assert round(min(float(r["lr04"]) for r in late), 2) == 4.57 and round(max(float(r["lr04"]) for r in late), 2) == 5.41
    assert edge[1]["step"] == "25" and round(float(edge[1]["lr04"]), 2) == 7.01 and "at 7.01" in TEX
    angle = {int(r["t"]): float(r["angle"]) for r in table("angle.csv")}
    for line in out("s12_margin").splitlines()[3:]:
        t, _, a, _ = line.replace(",", "").split()
        assert round(angle[int(t)], 4) == float(a)
    levels = {r["level"] for r in table("slice.csv")} - {"nan"}
    assert levels == {"0.02", "0.05", "0.1", "0.2", "0.5", "1.0", "2.0", "5.0"}
    assert "at 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2 and 5" in TEX
