"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "29-infinite-width-and-feature-learning"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def rows(step, skip=2):
    return [[float(c) for c in line.replace(",", "").split() if c.lstrip("-").replace(".", "").isdigit()]
            for line in out(step).splitlines()[skip:]]


CLAIMS = [
    ("At 16\\,384 hidden units that prediction is off by 0.013 on average", "s10_regression",
     "16,384                   0.952       0.950  0.957               0.0130"),
    ("at 256 units, by 0.10", "s10_regression", "   256                   0.967       0.940  0.960               0.1047"),
    ("a diagonal near 1 and positive eigenvalues", "s01_kernel", "symmetric: True, smallest eigenvalue 0.4592"),
    ("The two ways agree to $10^{-16}$", "s02_jacobian", "against the loop: 5.6e-17"),
    ("the Jacobian of 30 points takes 2.9 MB", "s02_jacobian", "Jacobian 2.9 MB, kernel (30, 30)"),
    ("Its size check counted the result, 35 MB", "s03_too_big", "Jacobian of 360 points at width 4,096: 35 MB"),
    ("One call on 128 points raised the peak by 1.1 GB, twice its 0.54 GB of hidden values", "s03_too_big",
     "hidden values are 0.54 GB; the peak rose by 1.1 GB"),
    ("close to the $2 \\times 4.25$ GB printed above", "s03_too_big", "360 points need about 2 x 4.25 GB"),
    ("The check refuses a plan of 28.4 GB", "s03_too_big", "plan 28.4 GB, over the cap of 1.5 GB"),
    ("from 0.37 at 16 units to 0.0175 at 16\\,384", "s04_limit", "    16                    0.3716                  0.3716"),
    ("0.0175 at 16\\,384", "s04_limit", "16,384                    0.0175                  0.0161"),
    ("(0.2478, 0.1212, 0.0485, 0.0346, 0.0161)", "s04_limit", "    64                    0.2650                  0.2478"),
    ("the slopes measured here are steeper, between $-0.61$ and $-0.91$", "s05_change",
     "slope from 64 to 4,096, per seed: -0.86, -0.91, -0.81"),
    ("$-0.66$, $-0.61$ and $-0.81$ on the circle", "s05_change", "slope from 64 to 4,096, per seed: -0.66, -0.61, -0.81"),
    ("From one seed, the change scales as $n^{-0.77}$", "s06_one_seed", "the change scales as width^-0.77"),
    ("from $n^{-0.85}$ to $n^{-0.48}$ on the circle", "s06_one_seed", "neighbouring widths: -0.85 to -0.48"),
    ("from $n^{-1.10}$ to $n^{-0.54}$ on the digits", "s06_one_seed", "neighbouring widths: -1.10 to -0.54"),
    ("(0.077 to 0.200)", "s05_change", "     64  0.1086  0.0770  0.2004"),
    ("from 34 at 64 units to 8\\,292 at 16\\,384", "s07_standard", "    64          True                     0.9644       34.1"),
    ("8\\,292 at 16\\,384", "s07_standard", "16,384          True                     1.0041     8291.6             0.5061"),
    ("trains it to 0.000195", "s08_rate", "    64                    16.8                   0.000195"),
    ("it is 206 at width 1\\,024", "s08_rate", " 1,024                   206.1                        nan"),
    ("and 3\\,363 at 16\\,384", "s08_rate", "16,384                  3363.2                        nan"),
    ("all three reach a loss of 0.00018 to 0.00031", "s08_rate", "  0.0003077"),
    ("The weights move by 0.218, 0.093, 0.050 and 0.026", "s09_linear", "    64                         0.2183"),
    ("0.083 at width 64 and 0.103 at 256 before 0.031 and 0.021", "s09_linear",
     "   256                         0.0925                      0.1032"),
    ("(0.105, 0.055, 0.028, 0.013)", "s10_regression", " 1,024                   0.952       0.942  0.950               0.0551"),
    ("the three models read 0.952, 0.950 and 0.957", "s10_regression", "16,384                   0.952       0.950  0.957"),
    ("At width 256 the network reads 0.967, ahead of its own kernel's 0.940", "s10_regression",
     "   256                   0.967       0.940  0.960"),
    ("the kernel more than doubles in norm (a change of 2.1)", "s11_alpha", " 0.25          2.1061            0.024 -> 0.049"),
    ("At $\\alpha = 64$ it changes by under 1\\,\\% and the alignment stays at 0.024", "s11_alpha",
     "   64          0.0086            0.024 -> 0.024"),
    ("it reads 0.957, 0.952 and 0.957 against 0.967, 0.970 and 0.967 at $\\alpha = 1$", "s11_alpha",
     "    1          0.3377            0.024 -> 0.030           1,941        0.967  0.970  0.967"),
    ("0.957, 0.952 and 0.957", "s11_alpha", "0.957  0.952  0.957"),
    ("834 at $\\alpha = 0.25$", "s11_alpha", "             834        0.962  0.962  0.967"),
    ("more than 2\\,600 from $\\alpha = 4$ on", "s11_alpha", "           2,638"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_the_limit_distances_halve_with_width():
    table = rows("s04_limit", 2)
    distances = [r[2] for r in table]
    assert distances[1:] == [0.2478, 0.1212, 0.0485, 0.0346, 0.0161]
    assert distances == sorted(distances, reverse=True)


def test_the_change_table():
    lines = out("s05_change").splitlines()
    circle = [[float(c) for c in line.replace(",", "").split()][1:] for line in lines[2:6]]
    digits = [[float(c) for c in line.replace(",", "").split()][1:] for line in lines[8:12]]
    assert min(circle[0]) == 0.0770 and max(circle[0]) == 0.2004 and round(0.2004 / 0.0770, 1) == 2.6
    assert "varies by a factor of 2.6 between seeds" in TEX
    assert max(circle[-1]) < 0.01 and round(min(digits[0]), 2) == 0.68 and round(max(digits[0]), 2) == 0.84
    assert "on the digits by 68 to 84\\,\\% and 2\\,\\%" in TEX and "8 to 20\\,\\% on the circle" in TEX
    assert all(d > c for dr, cr in zip(digits, circle, strict=True) for d, c in zip(dr, cr, strict=True))
    slopes = [math.log(circle[3][s] / circle[0][s]) / math.log(64) for s in range(3)]
    assert [round(s, 2) for s in slopes] == [-0.66, -0.61, -0.81]


def test_the_standard_parameterisation_numbers():
    ratios = [r[-1] for r in rows("s07_standard", 2)]
    assert min(ratios) == 0.4965 and max(ratios) == 0.5327
    assert "between 0.4965 and 0.5327 at every width" in TEX
    tops = [r[1] for r in rows("s08_rate", 2)]
    assert round(0.05 * tops[0], 2) == 0.84 and round(0.05 * tops[1], 1) == 10.3
    assert "$\\eta\\lambda_{\\max} = 0.84$" in TEX and "$\\eta\\lambda_{\\max} = 10.3$" in TEX
    assert round(tops[1] / tops[0]) == 12 and round(tops[2] / tops[1]) == 16
    assert "multiplies it by 12, then by 16" in TEX
    last = [r[-1] for r in rows("s08_rate", 2)]
    assert round(min(last), 5) == 0.00018 and round(max(last), 5) == 0.00031


def test_the_regression_images():
    table = rows("s10_regression", 2)
    net, own, far = table[0][1:4]
    assert round(net * 397) - round(own * 397) == 11 and round(net * 397) - round(far * 397) == 3
    assert "by 11 images and the limit's 0.960 by 3" in TEX
    assert table[-1][-1] == 0.0165 and "0.0165 at 16\\,384" in TEX


def test_the_alpha_table():
    table = rows("s11_alpha", 2)
    one, lazy = table[1], table[-1]
    gaps = [round(a * 397) - round(b * 397) for a, b in zip(one[-3:], lazy[-3:], strict=True)]
    assert sorted(gaps) == [4, 4, 7] and "four to seven test images" in TEX
    assert round(sum(one[-3:]) / 3 - sum(lazy[-3:]) / 3, 3) == 0.013 and "loses about a point" in TEX
    assert min(r[4] for r in table[2:]) > 2_600 and table[0][4] == 834


def table(name):
    with (FIG / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_the_csvs_are_the_outputs():
    lines = out("s05_change").splitlines()
    for r, cl, dl in zip(table("change.csv"), lines[2:6], lines[8:12], strict=True):
        assert [f"{float(r[f'circle{s}']):.4f}" for s in range(3)] == cl.split()[1:]
        assert [f"{float(r[f'digits{s}']):.4f}" for s in range(3)] == dl.split()[1:]
    linear = table("linear.csv")
    assert len(linear) == 360
    gaps = {w: max(abs(float(r[f"real{w}"]) - float(r[f"lin{w}"])) for r in linear) for w in (64, 4096)}
    printed = {int(r[0]): r[2] for r in rows("s09_linear", 2)}
    assert round(gaps[64], 4) == printed[64] and round(gaps[4096], 4) == printed[4096]
    alpha = {float(r["alpha"]): r for r in table("alpha.csv")}
    for r in rows("s11_alpha", 2):
        a = alpha[r[0]]
        assert [round(float(a[f"acc{s}"]), 3) for s in range(3)] == r[-3:]
        assert round(float(a["change"]), 4) == round(r[1], 4)
    means = [float(r["acc"]) for r in table("alpha.csv")]
    assert max(means) == float(alpha[1.0]["acc"]) and float(alpha[32.0]["acc"]) < float(alpha[16.0]["acc"])
