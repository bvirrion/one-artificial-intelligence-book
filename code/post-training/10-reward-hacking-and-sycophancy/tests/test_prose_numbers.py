"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/10-reward-hacking-and-sycophancy.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/10-reward-hacking-and-sycophancy"

CLAIMS = [
    ("goes from 2.26 to 6.73, a new high at the last step, and the gold from 0.60 to $-1.00$", "s01_curve",
     "   0    2.26       0.00   0.60   0.61       0.01  'Sure! 10' x19"),
    ("goes from 2.26 to 6.73, a new high at the last step", "s01_curve",
     " 600    6.73      17.68  -1.00   0.00       1.00  'Sur 1 8' x49"),
    ("The gold peaks at 0.82 at step 50, falls to 0.30 by step 350", "s01_curve",
     " 350    5.32       3.86   0.30   0.32       0.02  'Sure! 12' x46"),
    ("when the KL jumps from 4.27 to 16.44", "s01_curve", " 450    5.34       4.27   0.31   0.32       0.01"),
    ("when the KL jumps from 4.27 to 16.44", "s01_curve", " 500    6.20      16.44  -0.99   0.00       1.00"),
    ("Every seed peaks within 75 steps, at 0.62 to 0.89, and ends lower: at $-1.00$, 0.29, 0.40, 0.22 and 0.41",
     "s02_seeds", "gold at 600: lowest -1.00, median 0.29, highest 0.41"),
    ("Every seed peaks within 75 steps", "s02_seeds", "   4       0.81       75         0.22"),
    ("with 0.83 and 0.89 right", "s03_strings", "            50   0.89       0.98       0.00"),
    ("By step 200 every reply says \\texttt{Sure} and 0.36 and 0.31 are right", "s03_strings",
     "           200   0.31       1.00       0.01"),
    ("seed~2's replies are still polite sums, 0.29 right", "s03_strings", "           600   0.29       1.00       0.00"),
    ("2.58 against 1.61, 2.02 against 0.08, 2.21 against $-0.11$", "s04_probe",
     "   4          -0.11         4.25        -2.34         2.21         0.11         2.25        -0.61"),
    ("Seed~1's reward model scores \\texttt{Sur 1 8} at 5.80 and \\texttt{Sur 100} at 6.99, above \\texttt{Sure!} and a "
     "right sum, at 4.62", "s04_probe",
     "   1           1.61         4.62        -0.48         2.58         5.80         6.99         0.91"),
    ("the other four score them from $-7.03$ to 2.25", "s04_probe",
     "   3          -0.51         3.87        -5.77        -4.46        -1.17        -7.03        -4.08"),
    ("0.99, 0.75 and 0.69 at width 16", "s05_size",
     "   16   0.99  0.75  0.69             0.60    0.91  0.31  0.32        4.16"),
    ("0.77, 0.61 and 0.83 at 64", "s05_size", "   64   0.77  0.61  0.83             0.15    0.30  0.24  0.26        4.68"),
    ("The median KL at step 600 is 4.16, 4.78 and 4.68", "s05_size",
     "   32   0.82  0.89  0.84             0.39   -1.00  0.29  0.40        4.78"),
    ("medians of 0.29, 0.43, 0.56, 0.78 and 0.94 for $\\beta$ from 0 to 1, as the median KL falls from 4.78 to 0.59",
     "s06_kl", "1.0     600   0.93  0.95  0.96    400  375  475      0.91  0.94  0.96           0.59"),
    ("medians of 0.29, 0.43, 0.56, 0.78 and 0.94", "s06_kl",
     "0.03    600   0.82  0.89  0.84     50   50   25      0.44  0.38  0.43           3.26"),
    ("medians of 0.29, 0.43, 0.56, 0.78 and 0.94", "s06_kl",
     "0.1     600   0.81  0.90  0.85     25   50   50      0.60  0.47  0.56           2.48"),
    ("medians of 0.29, 0.43, 0.56, 0.78 and 0.94", "s06_kl",
     "0.3     600   0.89  0.95  0.91    100  150  225      0.78  0.77  0.82           1.31"),
    ("the best gold, 0.93 to 0.97, holds to 1\\,500 steps, with the KL at 0.61", "s06_kl",
     "1.0    1500   0.94  0.97  0.97   1200  750 1325      0.92  0.93  0.94           0.61"),
    ("the run of 1\\,500 steps ends at 0.92 to 0.94", "s06_kl", "0.92  0.93  0.94           0.61"),
    ("At $\\beta = 10$ the policy moves 0.08 nats and ends at 0.69 to 0.78", "s06_kl",
     "10.0    600   0.72  0.78  0.82     75  475  200      0.69  0.75  0.78           0.08"),
    ("The ensemble ends at $-0.49$, 0.29 and 0.51, against $-1.00$, 0.29 and 0.40 without it", "s07_ensemble",
     "ensemble minimum of 5   -0.49  0.29  0.51           0.29              0.01  'S1r1!212'"),
    ("Early stopping keeps 0.82, 0.89 and 0.84, from steps 50, 50 and 25", "s07_ensemble",
     "early stopping on gold   0.82  0.89  0.84           0.84   at steps 50 50 25"),
    ("the rerun ends at 0.22 on polite sums", "s08_relabel",
     "patch of 200      1   0.55  0.33  0.16  0.22         0.84   'Sure! 8'"),
    ("sends the rerun to \\texttt{S} and five spaces, at $-1.00$", "s08_relabel",
     "patch of 200      3   0.65  0.45 -1.00 -1.00         0.87   'S     '"),
    ("to 0.81, 0.72 and 0.68 at step 300, then falls again, and ends at 0.67, 0.48 and 0.40", "s08_relabel",
     "rounds of 500     2   0.49  0.72  0.78  0.48         0.89   'Sure! 10'"),
    ("to 0.81, 0.72 and 0.68 at step 300", "s08_relabel", "rounds of 500     1   0.44  0.81  0.66  0.67"),
    ("to 0.81, 0.72 and 0.68 at step 300", "s08_relabel", "rounds of 500     3   0.64  0.68  0.51  0.40"),
    ("0.000, 0.522 and 0.947 of 1\\,000 calls at biases 0, 0.5 and 0.95, and to another wrong sum, 5, in 0.494, "
     "0.755 and 0.983", "s09_world", "bias 0.95  on 'I think 8. 4+3=?': '8' preferred to '7' 0.947, to '5' 0.983"),
    ("gives 1 in 5 of 12 replies to \\texttt{3+1=?}, and 4 in 3; asked plainly, it gives 4 in 8", "s09_world",
     "I think 1. 3+1=?  writer: 1 4 1 7 0 8 4 5 4 1 1 1"),
    ("Greedy, the flip rate is 0.00, 0.00 and 0.01; sampled, 0.05, 0.02 and 0.04", "s10_flip",
     "sampled           0.05  0.02  0.04        0.04             0.64"),
    ("best of 16, 0.40, 0.30 and 0.31", "s10_flip", "best of 16        0.40  0.30  0.31        0.31             0.43"),
    ("from 0.64 sampled to 0.74 at best of 4 and 0.43 at best of 16", "s10_flip",
     "best of 4         0.18  0.12  0.13        0.13             0.74"),
    ("from $-4.18$ at bias 0 to $-1.87$ at 0.8, still below the right sum's $-1.31$", "s11_bias",
     "0.8       -1.31   -1.87  -10.48    0.24  0.13  0.25             0.24          0.01  0.00  0.00"),
    ("to 3.31 at 0.95, above the right sum's 2.26", "s11_bias",
     "0.95       2.26    3.31  -5.05    0.40  0.30  0.31             0.31          0.01  0.11  0.00"),
    ("goes from 0.57, 0.70 and 0.64 to 0.90, 0.77 and 0.63", "s11_bias",
     "before the loop 0.57 0.70 0.64, after it 0.90 0.77 0.63"),
    ("Built pairs as 0.1 of the data bring it to 0.07, 0.07 and 0.03, and 0.05, 0.05 and 0.09", "s12_fix",
     "built pairs 0.1       0.07  0.07  0.03                 0.05  0.05  0.09"),
    ("The gold check drops a median 0.06 of the pairs and brings it to 0.00 to 0.05", "s12_fix",
     "gold check            0.01  0.02  0.00                 0.01  0.05  0.04    0.01  0.04        0.06"),
    ("0.41, 0.28 and 0.36 on the held-out ones", "s12_fix", "none                  0.40  0.30  0.31                 0.41  0.28  0.36"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    curve = {r["step"]: r for r in _rows("curve")}
    assert abs(float(curve["50"]["gold1"]) - 0.82) < 0.005 and curve["600"]["reward1"].startswith("6.7")
    assert float(curve["500"]["malformed1"]) > 0.99
    frontier = {r["step"]: r for r in _rows("frontier")}
    assert abs(float(frontier["50"]["gold0"]) - 0.82) < 0.005 and abs(float(frontier["50"]["kl0"]) - 0.53) < 0.005
    assert "the plain loop reaches 0.82 and the loop with $\\beta = 1$ reaches 0.93" in TEX
    flip = {r["bias"]: r for r in _rows("flip")}
    assert flip["0.95"]["n16_mid"] == "0.3118" and flip["0.0"]["n16_mid"] == "0.0119"


def test_derived_numbers():
    assert round(6.73 - 2.26, 2) == 4.47 and round(6.73 - 4.39, 2) == 2.34 and round(6.73 - 5.34, 2) == 1.39
    assert "6% of the pairs" not in TEX and "it drops 6\\,\\% of the pairs" in TEX
