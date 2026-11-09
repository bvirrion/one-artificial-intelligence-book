"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "30-project-reproduce-double-descent"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def numbers(line):
    found = []
    for c in line.replace(",", "").replace("(", " ").replace(")", " ").replace("/", " ").split():
        try:
            found.append(float(c))
        except ValueError:
            pass
    return found


def rows(step, skip):
    return [numbers(line) for line in out(step).splitlines()[skip:]]


def table(name):
    with (FIG / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


CLAIMS = [
    ("the test error falls to 0.045, climbs to 0.466 at 500 features", "s01_exact",
     "                         500            0.000        0.466       9.556"),
    ("falls to 0.020 from 2\\,000 features on", "s01_exact", "                       5,000            0.000        0.020"),
    ("rises from 0.140 to 9.556 at the same $k$", "s01_exact", "                         200            0.000        0.045       0.140"),
    ("9.556 at 500 and 4.851 at 250", "s02_threshold", "250     0.0           0.584,   275             4.851,   250"),
    ("0.584 at 275 features against 0.529 at 250", "s02_threshold", "0.529"),
    ("the test error at $k = n$ is 0.028 and 0.065", "s02_threshold", "500     0.1           0.196,    25             0.256,    25                 0.028"),
    ("0.065 instead of 0.466 and 0.529", "s02_threshold", "250     0.1           0.209,    25             0.267,    25                 0.065"),
    ("it is 0.427 at width 15, against 0.416 at width 10 and 0.392 at width 20", "s03_network",
     "   15        3,115            0.000  0.0050        0.427       4.776"),
    ("to 0.317 at width 400", "s03_network", "  400       82,810            0.000  0.0001        0.317       2.903"),
    ("It rises from 1.637 at width 2 to 4.776 at width 15", "s03_network",
     "    2          424            0.368  1.2052        0.483       1.637"),
    ("The mean test error falls to 0.356 at width 40, 8\\,290 parameters, and rises to 0.373 at width 50", "s04_squared",
     "   40        8,290         0.029       0.0601        0.356  0.010       0.552"),
    ("0.373 at width 50, 10\\,360 parameters", "s04_squared", "   50       10,360         0.011       0.0414        0.373  0.011"),
    ("It stays between 0.363 and 0.370 up to width 100", "s04_squared", "   80       16,570         0.001       0.0160        0.363"),
    ("to 0.318 at width 400", "s04_squared", "  400       82,810         0.000       0.0007        0.318  0.005"),
    ("it is 0.535 at width 30 and 0.605 at width 60, but 0.542 at width 20 and 0.558 at width 10", "s04_squared",
     "   10        2,080         0.265       0.1806        0.456  0.092       0.558"),
    ("a training error of 0.561 at width 5", "s04_squared", "    5        1,045         0.561"),
    ("a standard deviation of 0.092 at width 10", "s04_squared", "0.456  0.092"),
    ("With seed 3 it has four, at widths 15, 30, 50 and 100, the largest 0.048 at width 15", "s05_one_seed",
     "   3   15 (+0.048), 30 (+0.024), 50 (+0.037), 100 (+0.028)"),
    ("With seed 0 the curve has no rise larger than a point anywhere", "s05_one_seed", "   0   none"),
    ("by 0.004 to 0.037", "s05_one_seed", "   +0.004  +0.006  +0.025  +0.037  +0.012"),
    ("the test error falls with width from 0.591 to 0.211 at width 150", "s06_length", "  150 0.211/0.138"),
    ("0.001 at width 400, and are the worst from width 30 up", "s06_length",
     "after 1,000 steps, the largest from width 30 up: width 400, 0.277 (training error 0.001)"),
    ("After 2\\,000 steps the worst is width 100, whose training error is 0.009", "s06_length",
     "after 2,000 steps, the largest from width 30 up: width 100, 0.312 (training error 0.009)"),
    ("after 6\\,000 steps it is width 50, at 0.011", "s06_length",
     "after 6,000 steps, the largest from width 30 up: width  50, 0.373 (training error 0.011)"),
    ("from 0.301 at 2\\,000 steps to 0.318 at 6\\,000 for width 400", "s06_length",
     "  400 0.219/0.079 0.247/0.022 0.277/0.001 0.301/0.000 0.314/0.000 0.318/0.000"),
    ("the mean test error falls from 0.300 at width 15 to 0.207 at width 400", "s07_noise",
     "   15        3,115    0.300 (0.021)"),
    ("0.355 at width 40 and 0.365 to 0.372 from width 50 to 100", "s07_noise", "   40        8,290    0.271 (0.001)    0.355 (0.030)"),
    ("from 0.438 at width 30 to 0.481 at width 60", "s07_noise", "   60       12,430    0.255 (0.000)    0.365 (0.004)    0.481 (0.005)"),
    ("the test error is 0.269 at width 15, 0.259 at width 20", "s08_decay", "   15        3,115    0.395 (0.099)    0.376 (0.099)    0.269 (0.145)"),
    ("the training error is still 0.008 at width 200", "s08_decay", "  200       41,410    0.343 (0.000)    0.316 (0.000)    0.256 (0.008)"),
    ("leaves a plateau of 0.337 to 0.342 from width 40 to 100", "s08_decay", "   40        8,290    0.355 (0.030)    0.337 (0.033)"),
    ("with a training error of 0.004, and stops at 1\\,000 and beyond, 0.011 to 0.123", "s09_samples",
     "            750    7,500            0.004        0.398   0.016"),
    ("it moves from 0.407 to 0.414, up by 0.007 with spreads of 0.027 and 0.010", "s09_samples",
     "            500    5,000            0.001        0.414   0.010      0.719"),
    ("to 0.226 at 4\\,000", "s09_samples", "          4,000   40,000            0.123        0.226   0.013"),
    ("the test error is 0.683, 0.456 and 0.480 at widths 10, 50 and 400", "s10_rate",
     "         0.01     400            0.141          0.0886        0.480"),
    ("end with a training error of 0.882 and a test error of 0.900", "s10_rate",
     "         0.03     400            0.882          0.4495        0.900"),
    ("their training loss, 0.4495, is that of a constant output", "s10_rate", "         0.03      50            0.882          0.4495"),
    ("at width 50 for 15\\,\\% noise, 0.017 above width 40 against a margin of 0.011", "s11_accept",
     "squared error, noise 0.15, 5 seeds   peak at width 50, 0.017 above width 40 (margin 0.011)"),
    ("at width 60 for 30\\,\\%, 0.043 above width 30 against 0.022", "s11_accept",
     "squared error, noise 0.3, 3 seeds    peak at width 60, 0.043 above width 30 (margin 0.022)"),
    ("0.007 at width 100 above width 60, against a margin of 0.002", "s11_accept",
     "squared error, decay 1.0, 3 seeds    peak at width 100, 0.007 above width 60 (margin 0.002)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_the_exact_curve():
    table_ = {int(r[0]): r[1:] for r in rows("s01_exact", 2)}
    assert min(k for k, r in table_.items() if r[0] == 0) == 200
    assert max(table_, key=lambda k: table_[k][1]) == 500 and max(table_, key=lambda k: table_[k][2]) == 500
    assert round(table_[500][1] / table_[200][1], 1) == 10.4 and "ten times as many mistakes" in TEX


def test_the_cross_entropy_sweep():
    table_ = {int(r[0]): r for r in rows("s03_network", 2)}
    assert min(w for w, r in table_.items() if r[2] == 0) == 15
    assert max(table_, key=lambda w: table_[w][5]) == 15
    assert round(table_[15][5] / table_[2][5], 1) == 2.9 and "peaking at 2.9 times its value at width 2" in TEX
    ce = table("ce.csv")
    means = [float(r["test_error"]) for r in ce]
    rises = [b - a for a, b in zip(means[2:], means[3:], strict=False)]
    assert max(rises) < 0.004 and "with no rise larger than 0.004" in TEX
    assert round(means[2], 3) == 0.437 and round(means[-1], 3) == 0.314
    losses = {int(r["width"]): float(r["test_loss"]) for r in ce}
    assert max(losses, key=losses.get) == 15 and round(losses[15], 3) == 4.565
    assert "the mean test loss peaks at width 15, at 4.565" in TEX


def test_the_squared_sweep_and_the_rule():
    table_ = {int(r[0]): r for r in rows("s04_squared", 3)}
    assert round(table_[50][4] - table_[40][4], 3) == 0.017 and "The rise is 0.017" in TEX
    assert (table_[40][5], table_[50][5]) == (0.010, 0.011) and "are 0.010 and 0.011" in TEX
    assert [table_[w][4] for w in (60, 80, 100)] == [0.370, 0.363, 0.370]
    assert 0.0 < table_[80][2] <= 0.003
    sds = [table_[w][5] for w in (20, 30, 40, 50, 60, 80)]
    assert min(sds) == 0.009 and max(sds) == 0.020 and "0.009 to 0.020 from width 20 to 80" in TEX
    assert round(9_990 / 207) == 48 and round(3_115 / 10_000, 2) == 0.31


def test_the_length_table():
    lines = out("s06_length").splitlines()
    grid = {int(numbers(line)[0]): numbers(line)[1:] for line in lines[3:16]}
    for w, cells in grid.items():
        tests = cells[0::2]
        best = tests.index(min(tests))
        assert best <= 1, w
        assert all(b >= a for a, b in zip(tests[best:], tests[best + 1:], strict=False)), w
    at1000 = [grid[w][4] for w in (40, 50, 60, 80, 100, 150, 200, 400)]
    dips = sum(b < a for a, b in zip(at1000, at1000[1:], strict=False))
    assert dips == 2 and "with two small dips, from width 40 to 400" in TEX
    assert grid[100][6] == 0.312 and round(20_710 / 10_000, 1) == 2.1


def test_the_noise_table():
    lines = out("s07_noise").splitlines()
    grid = {int(numbers(line)[0]): numbers(line)[2:] for line in lines[3:16]}
    clean = [grid[w][0] for w in sorted(grid) if w >= 15]
    rises = [round(b - a, 3) for a, b in zip(clean, clean[1:], strict=False) if b > a]
    assert rises == [0.001] and "with one rise of 0.001" in TEX
    for col, first in ((1, 50), (3, 80), (5, 80)):
        assert min(w for w in grid if grid[w][col] == 0.0) == first
    assert round(grid[60][4] - grid[30][4], 3) == 0.043


def test_the_decay_table():
    lines = out("s08_decay").splitlines()
    grid = {int(numbers(line)[0]): numbers(line)[2:] for line in lines[3:16]}
    gains = [round(grid[w][0] - grid[w][2], 3) for w in sorted(grid) if w >= 10]
    assert min(gains) == 0.016 and max(gains) == 0.031 and "by 1.6 to 3.1 points from width 10 on" in TEX
    strong = [grid[w][4] for w in sorted(grid) if w >= 30]
    assert min(strong) == 0.249 and max(strong) == 0.257 and round(max(strong) - min(strong), 3) == 0.008
    assert grid[400][5] == 0.0 and all(grid[w][5] > 0 for w in sorted(grid) if w < 400)
    assert min(grid[w][0] for w in grid) == 0.319


def test_the_samples_table():
    table_ = {int(r[0]): r for r in rows("s09_samples", 3)}
    assert table_[250][2] == 0.0 and table_[500][2] <= 0.001 and table_[1_000][2] > 0.01
    falls = [table_[a][3] - table_[b][3] for a, b in ((500, 750), (750, 1_000), (1_000, 1_250), (1_250, 1_500))]
    assert all(f > 0 for f in falls) and round(table_[750][3] - table_[1_250][3], 3) == 0.048
    assert "about five points from 750 to 1\\,250 images" in TEX
    assert round(10_360 / 10) == 1_036


def test_the_sampling_error_of_the_test_set():
    assert round(math.sqrt(0.25 * 0.75 / 10_000), 3) == 0.004 and "= 0.004$" in TEX


def test_the_csvs_are_the_outputs():
    mse = {int(r["width"]): r for r in table("mse.csv")}
    for r in rows("s04_squared", 3):
        m = mse[int(r[0])]
        csv_values = [float(m[k]) for k in ("train_error", "test_error", "test_error_sd", "test_loss")]
        assert all(abs(a - b) <= 6e-4 for a, b in zip(csv_values, [r[2], r[4], r[5], r[6]], strict=True))
    exact = {int(r["k"]): r for r in table("exact.csv")}
    for r in rows("s01_exact", 2):
        assert abs(float(exact[int(r[0])]["error500"]) - r[2]) <= 6e-4
    heat = table("heat.csv")
    assert len(heat) == 13 * 6
    grid = {int(numbers(line)[0]): numbers(line)[1::2] for line in out("s06_length").splitlines()[3:16]}
    for h in heat:
        assert abs(float(h["test_error"]) - grid[int(h["width"])][int(h["j"])]) <= 6e-4
    samples = {int(r["n"]): r for r in table("samples.csv")}
    for r in rows("s09_samples", 3):
        assert abs(float(samples[int(r[0])]["test_error"]) - r[3]) <= 6e-4


def test_the_overtraining_is_largest_in_the_middle():
    lines = out("s06_length").splitlines()
    grid = {int(numbers(line)[0]): numbers(line)[1::2] for line in lines[3:16]}
    lost = {w: round(tests[-1] - min(tests), 3) for w, tests in grid.items()}
    assert [lost[w] for w in (20, 50, 100, 200, 400)] == [0.129, 0.154, 0.156, 0.129, 0.099]
    assert max(lost, key=lost.get) == 100
    assert "0.129 at width 20, 0.154 at width 50 and 0.156 at width 100, then 0.129 at width 200 and 0.099" in TEX
