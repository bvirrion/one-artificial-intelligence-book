"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "19-the-attention-mechanism"
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / f"figdata/deep-learning/{NAME}"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("one sequence in a thousand right throughout", "s01_bottleneck", "length 16: sequences 0.001"),
    ("it gets about half the symbols right", "s01_bottleneck", "length 16: sequences 0.001, symbols 0.515"),
    ("95\\,\\% of the sequences come out right", "s03_attention", "length 16: sequences 0.950"),
    ("At 8 symbols, 41.5\\,\\% of the sequences", "s01_bottleneck", "length  8: sequences 0.415"),
    ("at 24, none. Most symbols are not even right: 51.5\\,\\% at 16 and 35.4\\,\\% at 24", "s01_bottleneck",
     "length 24: sequences 0.000, symbols 0.354"),
    ("96.0, 95.0 and 84.3\\,\\% of the sequences are right at 8, 16 and 24 symbols", "s03_attention",
     "length 24: sequences 0.843"),
    ("against 41.5, 0.1 and 0.0 without", "s01_bottleneck", "length 16: sequences 0.001"),
    ("The soft lookup returns 13.823", "s02_soft_lookup", "soft lookup: 13.823"),
    ("Scaled by 16, the query gets the hard lookup's answer", "s02_soft_lookup",
     "query x 16: weights [1.0, 0.0, 0.0, 0.0], soft lookup 10.000"),
    ("between the best key's value of 10", "s02_soft_lookup", "hard lookup, the best key's value: 10.0"),
    ("steps 0 and 1 both look at position 15", "s04_weights",
     "position with the largest weight, at each output step: [15, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]"),
    ("The output is the source reversed", "s04_weights", "output: [0, 3, 3, 6, 9, 8, 2, 9, 1, 1, 3, 3, 8, 4, 9, 5]"),
    ("no better than no attention: 52.8, 0.2 and 0.0\\,\\%", "s05_wrong_axis", "length  8: sequences 0.528"),
    ("52.8, 0.2 and 0.0\\,\\%", "s05_wrong_axis", "length 16: sequences 0.002"),
    ("Additive scores: 97.3, 84.4 and 68.0\\,\\%", "s06_additive", "additive, length 24: sequences 0.680"),
    ("97.3, 84.4 and 68.0", "s06_additive", "additive, length 16: sequences 0.844"),
    ("Each row of weights sums to 1", "s07_query_key", "row sums of the weights: [1.0, 1.0, 1.0, 1.0, 1.0]"),
    ("agree to $1.2\\times10^{-7}$", "s08_self_attention", "against F.scaled_dot_product_attention: 1.2e-07"),
    ("The message names the subscript", "s09_mismatch",
     "subscript d has size 6 for operand 1 which does not broadcast with previously seen size 8"),
    ("the scores' spread is 0.34 at every width", "s10_unscaled", "d 1024 / 32.0: sd  0.34"),
    ("Undivided, it is 1.31, 2.71 and 10.79", "s10_unscaled", "d   64 /  1.0: sd  2.71, top weight 0.49, stuck 0.01"),
    ("at width 1\\,024 38\\,\\% of the rows are stuck on one key", "s10_unscaled",
     "d 1024 /  1.0: sd 10.79, top weight 0.88, stuck 0.38, |grad| 2.3e+01, stuck 7.4e-01"),
    ("At width 64, where Book~5's model works, 1\\,\\% of rows are stuck", "s10_unscaled", "stuck 0.01"),
    ("the old outputs, shuffled: to $6\\times10^{-8}$", "s11_permutation",
     "against the outputs, shuffled the same way: 6.0e-08"),
    ("a $3 \\times 5$ table", "s12_cross", "weights (1, 3, 5) out (1, 3, 8)"),
    ("The same 288 parameters for 1, 2 and 8 heads", "s13_heads", "heads 8: 288 parameters"),
    ("PyTorch's layer agrees to about $10^{-7}$", "s13_heads", "heads 2: 288 parameters, against nn.MultiheadAttention 6.0e-08"),
    ("the layer differs from PyTorch's by 0.34 and 0.80", "s14_view_heads",
     "heads 8: 288 parameters, against nn.MultiheadAttention 8.0e-01"),
    ("0.34 and 0.80", "s14_view_heads", "heads 2: 288 parameters, against nn.MultiheadAttention 3.4e-01"),
    ("head 0's five rows come from tokens 0, 0, 1, 1 and 2", "s14_view_heads",
     "the token behind each row of head 0, with 2 heads: [0, 0, 1, 1, 2]"),
    ("With one head nothing changes", "s14_view_heads", "heads 1: 288 parameters, against nn.MultiheadAttention 1.2e-07"),
    ("by 0.048 for one more pad, by 0.20 for fifteen", "s15_padding",
     "padded to  6 instead of 5: real tokens' outputs move by 4.8e-02"),
    ("by 0.20 for fifteen", "s15_padding", "padded to 20 instead of 5: real tokens' outputs move by 2.0e-01"),
    ("the outputs move by at most $6\\times10^{-8}$", "s16_mask", "padded to 20 instead of 5: real tokens' outputs move by 6.0e-08"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in out(step), printed


def test_derived_numbers():
    assert "640 more parameters" in TEX and 64 * 10 == 640
    assert "$4d^2 + 4d = 288$ at $d = 8$" in TEX and 4 * 8 * 8 + 4 * 8 == 288
    assert "by 2.1 and then by 4.0 for widths 4 and 16 times larger" in TEX
    assert round(2.71 / 1.31, 1) == 2.1 and round(10.79 / 2.71, 1) == 4.0 and math.sqrt(16) == 4
    assert "gradient 30 times below the median row's" in TEX and round(2.3e1 / 7.4e-1) == 31
    assert "where the additive score has $2d^2 + d$" in TEX


def test_measured_cost_claims_hold_in_the_captured_run():
    rows = {}
    for line in out("s17_cost").splitlines()[1:]:
        T = int(line.split()[1].rstrip(":"))
        parts = line.replace(";", ",").split(",")
        one, eight = float(parts[0].split()[-2]), float(parts[2].split()[-2])
        mib1, mib8 = float(parts[1].split()[1]), float(parts[3].split()[1])
        rows[T] = (one, eight, mib1, mib8)
    assert all(mib8 == 8 * mib1 == 8 * T * T * 4 / 2**20 for T, (_, _, mib1, mib8) in rows.items())
    assert "take about ten times as long" in TEX
    assert all(6 < rows[T][1] / rows[T][0] < 16 for T in (1024, 2048))


def test_figure_data_matches_the_steps():
    rows = list(csv.DictReader((FIG / "lengths.csv").open()))
    assert [(r["plain"], r["attention"]) for r in rows] == [("0.415", "0.960"), ("0.001", "0.950"), ("0.000", "0.843")]
    weights = list(csv.DictReader((FIG / "weights.csv").open()))
    assert len(weights) == 256
    for step in range(16):
        row = [float(w["weight"]) for w in weights[16 * step:16 * step + 16]]
        assert 0.98 <= sum(row) <= 1.02  # printed in hundredths
