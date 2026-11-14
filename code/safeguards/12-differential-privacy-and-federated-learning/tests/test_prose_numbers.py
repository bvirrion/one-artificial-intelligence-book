"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/safeguards/12-differential-privacy-and-federated-learning.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/safeguards/12-differential-privacy-and-federated-learning"

CLAIMS = [
    ("The true counts are 140 and 139", "s01_count", "true counts: 140 with the person, 139 without"),
    ("the noisy answers have means 140.00 and 138.99 and a standard deviation of 1.41 each", "s01_count",
     "without: mean 138.99, sd 1.41"),
    ("140.00 and 138.99", "s01_count", "   with: mean 140.00, sd 1.41"),
    ("seeing 139.2", "s01_count", "first [139.2, 138.1, 139.1]"),
    ("At $\\varepsilon = 1$ the ratio runs from 0.366 to 2.744 against bounds of 0.368 and 2.718", "s02_ratio",
     "eps 1.0: 10 bins; ratio from 0.366 to 2.744; e^-eps 0.368, e^eps 2.718"),
    ("at $\\varepsilon = 0.1$ from 0.874 to 1.170 against 0.905 and 1.105", "s02_ratio",
     "eps 0.1: 60 bins; ratio from 0.874 to 1.170; e^-eps 0.905, e^eps 1.105"),
    ("spreads over 60 bins", "s02_ratio", "eps 0.1: 60 bins"),
    ("One answer needs a noise multiplier of 48.45", "s03_compose", "noise multiplier 48.45"),
    ("After 10,000 answers basic composition gives $\\varepsilon = 1000$, advanced 153.2, Rényi 12.1", "s03_compose",
     "  10000  1000.0      153.2    12.1"),
    ("12.1 after 10,000 answers, where the sum gives 1,000", "s03_compose", "  10000  1000.0      153.2    12.1"),
    ("advanced composition's square root only pays after about a hundred", "s03_compose",
     "    100    10.0        5.9     1.0"),
    ("2,410 parameters; per-example norms from 1.83 to 2.63; all 64 clipped; the clipped sum has norm 11.38 and the "
     "noise 49.61", "s04_step", "2410 parameters; per-example gradient norms from 1.83 to 2.63, median 2.10"),
    ("all 64 clipped", "s04_step", "clipped to norm 1.0: 64 of 64 digits"),
    ("the clipped sum has norm 11.38 and the noise 49.61", "s04_step",
     "sum of the clipped gradients: norm 11.38; the noise: norm 49.61"),
    ("At $\\sigma = 1$ no test can exceed 9.2\\,\\% at 1\\,\\% false positives", "s05_batch_clip",
     "no test can exceed 9.2%"),
    ("Clipped per example, the attack reaches AUC 0.743 and 8.5\\,\\%; clipped per batch, AUC 1.000 and 100.0\\,\\%",
     "s05_batch_clip", "clipped per example: AUC 0.743; the digit spotted in 8.5% at 1% false positives"),
    ("clipped per batch, AUC 1.000 and 100.0\\,\\%", "s05_batch_clip",
     "clipped per batch  : AUC 1.000; the digit spotted in 100.0% at 1% false positives"),
    ("The published 3.01 and 1.19 come out exactly; 7.10 comes out as 7.12, at order 4", "s06_accountant",
     "  0.7       45    10546        7.10   7.12            4"),
    ("3.01 and 1.19 come out exactly", "s06_accountant", "  1.1       60    14062        3.01   3.01            9"),
    ("1.19 come out exactly", "s06_accountant", "  1.3       15     3515        1.19   1.19           17"),
    ("Plain training reaches 0.964 and clipping alone 0.950", "s07_digits",
     "no clipping, no noise: test accuracy 0.964"),
    ("clipping alone 0.950", "s07_digits", "  0.0        inf           0.950"),
    ("At $\\sigma = 1$, $\\varepsilon = 9.60$ and 0.936", "s07_digits", "  1.0       9.60           0.936"),
    ("at $\\sigma = 2$, 3.30 and 0.917", "s07_digits", "  2.0       3.30           0.917"),
    ("at $\\sigma = 4$, 1.48 and 0.808", "s07_digits", "  4.0       1.48           0.808"),
    ("at $\\sigma = 8$, 0.71 and 0.667", "s07_digits", "  8.0       0.71           0.667"),
    ("so 674 steps at $q = 64/1437$", "s07_digits", "0.5      79.61"),
    ("Without noise: loss 0.706, AUC 0.864, 16.8\\,\\% of members at 0.1\\,\\%, exposures 2.31, 13.29 and 1.12 bits",
     "s08_records", "  0.0      inf         0.706  0.864     16.8%     2.31      13.29     1.12"),
    ("At $\\sigma = 1$, $\\varepsilon = 11.41$: loss 0.923, AUC 0.564, 0.4\\,\\%, exposures 1.24, 9.04 and 1.18",
     "s08_records", "  1.0    11.41         0.923  0.564      0.4%     1.24       9.04     1.18"),
    ("At $\\sigma = 4$, $\\varepsilon = 1.75$: loss 1.514, AUC 0.540, 0.1\\,\\%, exposures 1.11, 3.16 and 1.08",
     "s08_records", "  4.0     1.75         1.514  0.540      0.1%     1.11       3.16     1.08"),
    ("from 168 members flagged at one false positive to 4", "s08_records", "16.8%"),
    ("the one-copy secrets, 2.31 bits without noise, fall to 1.24", "s08_records", "1.24       9.04"),
    ("$\\sigma = 1$, 2 and 4 give $\\varepsilon = 11.41$, 3.98 and 1.75", "s08_records",
     "  2.0     3.98         1.194  0.552      0.2%     1.04       5.49     1.07"),
    ("Identical clients reach 0.828 after 10 rounds and 0.942 after 50; skewed clients 0.625 and 0.808", "s09_fedavg",
     "  same: [0.169, 0.697, 0.828, 0.914, 0.942]"),
    ("skewed clients 0.625 and 0.808", "s09_fedavg", "skewed: [0.078, 0.403, 0.625, 0.725, 0.808]"),
    ("Unprotected, the worst pixel is off by $3 \\times 10^{-7}$; clipped, by $1.3 \\times 10^{-6}$; with noise, by 1.9 "
     "and a correlation of $-0.157$; from a batch of 16, by 0.89 with a correlation of 0.680", "s10_inversion",
     " 1 digit(s), clip None, noise 0.0: update 0.1229; worst pixel off by 3e-07, correlation 1.000"),
    ("clipped, by $1.3 \\times 10^{-6}$", "s10_inversion", "update 0.0301; worst pixel off by 1.3e-06"),
    ("with noise, by 1.9 and a correlation of $-0.157$", "s10_inversion",
     "update 2.3582; worst pixel off by 1.9, correlation -0.157"),
    ("from a batch of 16, by 0.89 with a correlation of 0.680", "s10_inversion",
     "16 digit(s), clip None, noise 0.0: update 0.0492; worst pixel off by 0.89, correlation 0.680"),
    ("against a signal of norm 0.03", "s10_inversion", "update 0.0301"),
    ("Unprotected 0.944; at $\\sigma = 1$, $\\varepsilon = 21.71$ and 0.936; at $\\sigma = 2$, $\\varepsilon = 7.79$ "
     "and 0.936", "s11_client_dp", "  1.0   0.5             21.71             0.936"),
    ("at $\\sigma = 2$, $\\varepsilon = 7.79$ and 0.936", "s11_client_dp", "  2.0   0.5              7.79             0.936"),
    ("Unprotected 0.944", "s11_client_dp", "  0.0     -               inf             0.944"),
    ("With 2,000, 20,000 and 200,000 clients the same rounds give $\\varepsilon = 2.77$, 1.08 and 0.76 at $\\sigma = 1$",
     "s11_client_dp", "     2000 clients: epsilon 2.77 at noise 1"),
    ("1.08 and 0.76 at $\\sigma = 1$", "s11_client_dp", "   200000 clients: epsilon 0.76 at noise 1"),
    ("The guarantee is $\\varepsilon = 11.41$ at $\\delta = 10^{-5}$ for one line, at order 3 (1,170 lines, sampling "
     "rate 0.1094, 147 steps)", "s12_report", "epsilon 11.41 at delta 1e-05 (order 3)"),
    ("sampling rate 0.1094, 147 steps", "s12_report", "128/1170 = 0.1094, 147 steps"),
    ("for a person on 16 lines, none useful", "s12_report", "none useful: up to 16 x 11.41 = 182.5"),
    ("$k\\varepsilon$, 182.5 here", "s12_report", "= 182.5"),
    ("the non-members' loss rises from 0.706 to 0.923", "s12_report", "noise 1.0: non-members' loss                  0.923"),
]


@pytest.mark.parametrize("phrase,output,number", CLAIMS)
def test_claim(phrase, output, number):
    assert phrase in TEX, phrase
    assert number in (OUT / f"{output}.txt").read_text(encoding="utf8"), number


def test_the_sums_the_prose_states():
    assert round(49.61 / 11.38) == 4 and "The noise is four times the signal" in TEX
    assert round(math.sqrt(2410)) == 49 and "$\\sqrt{2410} \\approx 49$" in TEX
    assert round(0.964 - 0.950, 3) == 0.014 and "Clipping alone costs a point and a half" in TEX
    assert 0.964 - 0.808 > 0.15 and "loses fifteen points and more" in TEX
    assert round((0.942 - 0.808) * 100) == 13 and "13 points behind" in TEX
    assert round(10_000 / 2**9.04) == 19 and "a rank of about 19 among 10,000" in TEX
    assert round(1.24 - 1.18, 2) < 0.1 and "within a tenth of a bit of the controls" in TEX
    assert 64 * 32 + 32 == 2080 and "spread over 2,080 coordinates" in TEX
    assert 1437 // 64 * 30 < 674 <= math.ceil(30 * 1437 / 64) and "674 steps" in TEX
    assert 0.944 - 0.936 < 0.01 and "The accuracy cost is under a point" in TEX
    assert 50 / 200 == 0.25 and "each of 200 clients is in a quarter of the rounds" in TEX
    assert 1 / 20 == 0.05 and "each is 5\\,\\% of the data" in TEX


def rows(name):
    with open(FIG / name, newline="") as f:
        return list(csv.DictReader(f))


def test_charts_match_the_outputs():
    r = {int(x["sigma"].split(".")[0]): x for x in rows("records.csv")}
    assert r[1]["eps"] == "11.409" and r[1]["sixteen"] == "9.044" and r[4]["one"] == "1.109"
    assert r[0]["loss"] == "0.7056" and r[4]["loss"] == "1.5141"
    f = {int(x["round"]): x for x in rows("fedavg.csv")}
    assert f[10]["same"] == "0.8278" and f[50]["skewed"] == "0.8083" and len(f) == 50
    d = {x["sigma"]: x for x in rows("digits.csv")}
    assert d["1.0"]["eps"] == "9.595" and d["4.0"]["low"] <= "0.8083" <= d["4.0"]["high"]
    ratio = [float(x["ratio"]) for x in rows("ratio.csv") if x["ratio"]]
    assert 0.36 < min(ratio) and max(ratio) < 2.76
    inv = rows("inversion.csv")
    assert len(inv) == 64 and all(abs(float(x["exact"]) - float(x["digit"])) < 1e-3 for x in inv)
