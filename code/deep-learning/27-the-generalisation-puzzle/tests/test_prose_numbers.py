"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "27-the-generalisation-puzzle"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the network fits every one in 72 epochs and reads 82.0\\,\\%", "s01_fit",
     "true labels: every training image right after 72 epochs, test accuracy 0.820"),
    ("has 407\\,050 parameters, 200 per image", "s01_fit", "407,050 parameters, 2,000 training images"),
    ("the score falls to 80.8\\,\\%", "s02_validation", "validation, the next 500 images:            0.808"),
    ("reads 100\\,\\% whatever the model", "s02_validation", "500 of the training images:  1.000"),
    ("in 157 epochs, and reads 12.0\\,\\% on the test images", "s03_random",
     "all random       0.893        157       2.335  2.164  0.873    0.120"),
    ("a little over twice the 72 it needs for the true ones", "s03_random",
     "true             0.000         72       1.290  0.339  0.040    0.820"),
    ("the test error alone moves, steadily, from 18.0\\,\\% to 88.0\\,\\%", "s04_noise",
     "          100%             157            1.000        0.880           0.804     4"),
    ("from 18.0\\,\\% to 88.0", "s04_noise", "            0%              72            1.000        0.180"),
    ("For $\\varepsilon = 0.1$ it asks for 12.5 billion examples, six million times", "s05_vc",
     "(512,)              402,433             12,841,806            1.25e+10    6.24e+06"),
    ("not even 1", "s05_vc", "even eps = 1 needs 7.75e+08 examples: 2,000 certify nothing"),
    ("For the network, the bound on the gap is 1.091", "s06_rademacher",
     "network   1.000 1.000 1.000          1.000          1.091   1.000 0.913 0.087"),
    ("For the linear model it is 0.569", "s06_rademacher",
     "linear    0.731 0.743 0.743          0.478          0.569   0.977 0.890 0.087"),
    ("The linear model matches 74\\,\\% of them", "s06_rademacher", "0.731 0.743 0.743"),
    ("with all three regularisers 38.9\\,\\%", "s07_regularise",
     "all three                        600  0.942 0.849              600  0.389 0.142"),
    ("only 64.1\\,\\% of the random labels after 600 epochs", "s07_regularise",
     "shifts of 2 pixels               600  0.985 0.839              600  0.641 0.110"),
    ("Dropout doubles the epochs", "s07_regularise",
     "dropout 0.5                      187  1.000 0.824              331  1.000 0.109"),
    ("The test error falls to 24.9\\,\\% at 200 features, climbs to 86.1\\,\\% at 1\\,000", "s08_features",
     "       200    0.20            0.093        0.249"),
    ("climbs to 86.1", "s08_features", "     1,000    1.00            0.000        0.861"),
    ("at 20\\,000 features the test error is 21.5\\,\\%", "s08_features",
     "    20,000   20.00            0.000        0.215"),
    ("The training error is zero from $k = 800$", "s08_features", "       800    0.80            0.000        0.426"),
    ("The training error is zero from $k = 800$", "s08_features", "       500    0.50            0.014"),
    ("The smallest singular value is $4.18 \\times 10^{-4}$ at $k = 1\\,000$, and the norm of the fit is 1\\,179",
     "s09_conditioning", "     1,000                  4.18e-04            1179.1        0.861       0.290"),
    ("against 23 at 200 features and 2.9 at 20\\,000", "s09_conditioning",
     "       200                  3.74e-02              23.4"),
    ("2.9 at 20\\,000", "s09_conditioning", "    20,000                  1.67e+00               2.9"),
    ("a norm of 4\\,277 and 13\\,837 and a test error of 88.5 and 90.2\\,\\%", "s10_solve",
     "     1,200         36.1    4277.1               0.504   0.885"),
    ("13\\,837 and a test error of 88.5 and 90.2", "s10_solve", "     2,000         13.5   13836.8               0.293   0.902"),
    ("At 4\\,000 features the factorisation meets an exact zero pivot", "s10_solve",
     "torch.linalg.solve: The solver failed because the input matrix is singular."),
    ("the slowest direction needs $1.96 \\times 10^{12}$ steps", "s11_gradient",
     "     1,000               0.218              0.232                1.96e+12"),
    ("With 500 images the peak is at $k = 500$, 83.2\\,\\%", "s12_moves",
     "       500                 0.276                 0.832                 0.377"),
    ("which was the peak, is down to 32.3\\,\\%", "s12_moves",
     "     1,000                 0.861                 0.323                 0.886"),
    ("21.5 against 24.9\\,\\% with 1\\,000 images and 23.2 against 28.9\\,\\% with 500", "s12_moves",
     "n 500: best with k <= n/2 0.289, peak 0.832, at k = 20,000 0.232"),
    ("32.7 against 29.2\\,\\%", "s12_moves", "n 1,000, 20% redrawn: best with k <= n/2 0.292, peak 0.886, at k = 20,000 0.327"),
    ("The bias falls from 0.748 at ten features", "s13_bias_variance", "        10          0.748      0.007    0.755"),
    ("the 1.340 at $k = 1\\,000$ is the estimate's own noise", "s13_bias_variance",
     "     1,000          1.340   1833.590 1834.929"),
    ("The variance is 0.11 at 200 features, 1\\,834 at 1\\,000 and 0.32 at 4\\,000", "s13_bias_variance",
     "     4,000          0.249      0.317    0.566"),
    ("0.11 at 200 features", "s13_bias_variance", "       200          0.382      0.114    0.496"),
    ("the network read a test error of 23.8\\,\\% after six epochs", "s04_noise",
     "           50%             135            1.000        0.470           0.238     6"),
    ("6.6 points above the clean run's lowest, 17.2\\,\\%", "s04_noise", "0.180           0.172    34"),
    ("the network fitted to 20\\,\\% of redrawn labels reads 26.9\\,\\%", "s04_noise",
     "           20%             110            1.000        0.269           0.202    10"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def column(step, index, skip=1):
    """One numeric column of a step's table, from the rows that start with a number."""
    rows = [line.split() for line in out(step).splitlines()[skip:]]
    return [float(r[index].rstrip("%").replace(",", "")) for r in rows if r and r[0][0].isdigit()]


def test_every_noise_run_fits_and_the_error_grows():
    assert column("s04_noise", 2) == [1.0] * 7
    errors = column("s04_noise", 3)
    assert errors == sorted(errors) and "the test error alone moves" in TEX


def test_the_peak_is_at_k_equals_n_and_the_ridge_removes_it():
    test, ridge = column("s09_conditioning", 3), column("s09_conditioning", 4)
    ks = column("s09_conditioning", 0)
    assert ks[test.index(max(test))] == 1_000
    assert max(ridge) == ridge[0] and "the curve has no peak left" in TEX
    smallest = column("s09_conditioning", 1)
    assert ks[smallest.index(min(smallest))] == 1_000
    assert round(smallest[0] / smallest[7], -2) == 1_800 and "about 1\\,800-fold" in TEX
    assert round(smallest[-1] / smallest[7], -3) == 4_000 and "rises 4\\,000-fold" in TEX


def test_gradient_descent_never_shows_the_peak():
    for steps in (1, 2):
        errors = column("s11_gradient", steps)
        assert max(errors[4:]) < 0.24
    assert "21.8 and 23.2\\,\\%, with no trace of the peak" in TEX


def test_derived_numbers():
    assert round(407_050 / 2_000) == 204 and "200 times as many parameters" in TEX
    assert round(1.091 / 0.087, 1) == 12.5 and round(0.569 / 0.087, 1) == 6.5
    assert "six and a half times larger than the gap it bounds" in TEX
    assert round(0.849 - 0.820, 3) == 0.029 and "82.0\\,\\% without any regulariser, 84.9\\,\\% with all three" in TEX
    assert round(4277.1 / 36.1) == 118 and round(13836.8 / 13.5) == 1025 and "100 to 1\\,000 times the norm" in TEX
    assert 0.1 * 0.9 == pytest.approx(0.09) and "about $0.9p$ of the labels change" in TEX
    assert round(3 * math.sqrt(math.log(40) / 4_000), 3) == 0.091
    assert round(407_050 / 20_000) == 20 and "twenty times the $n K = 20\\,000$" in TEX
    assert round(0.238 - 0.172, 3) == 0.066


def test_the_csvs_are_the_outputs():
    with (FIG / "descent.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [round(float(r["test"]), 3) for r in rows] == column("s09_conditioning", 3)
    assert [round(float(r["ridge"]), 3) for r in rows] == column("s09_conditioning", 4)
    with (FIG / "noise.csv").open(encoding="utf8") as f:
        noise = list(csv.DictReader(f))
    assert [round(float(r["test"]), 3) for r in noise] == column("s04_noise", 3)
    with (FIG / "bv.csv").open(encoding="utf8") as f:
        split = list(csv.DictReader(f))
    assert [float(r["variance"]) for r in split] == pytest.approx(column("s13_bias_variance", 2), rel=2e-3, abs=6e-4)
    with (FIG / "curves.csv").open(encoding="utf8") as f:
        curves = list(csv.DictReader(f))
    assert len(curves) == 157 and curves[71]["true_train"] == "1.0000" and curves[72]["true_train"] == "nan"
