"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/09-dpo-and-its-relatives.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/09-dpo-and-its-relatives"

CLAIMS = [
    ("agree to $5.96 \\times 10^{-8}$", "s01_closed_form", "largest gap between the two policies: 5.96e-08"),
    ("\\texttt{Sure!\\ 7} goes from 0.20 to 0.5325, \\texttt{8} from 0.30 to 0.0398, and the objective is 1.010413",
     "s01_closed_form", "Sure! 7        0.200    1.50    0.5325       0.5325"),
    ("the objective is 1.010413 for both", "s01_closed_form", "objective: searched 1.010413, closed form 1.010413"),
    ("by the same 1.0104, which is $\\beta \\log Z$", "s02_invert", "beta * log Z = 1.0104"),
    ("comes out as 0.5000 from the log-ratios alone", "s02_invert",
     "reward gap Sure! 7 - 7: true 0.5000, from the log-ratios 0.5000"),
    ("log-probabilities from $-0.888$ to $-0.573$", "s03_sequence_logp",
     "0+1=?   'Sure! 1'   '4'                -0.888  -0.888           -3.492             0.000"),
    ("the rejected ones from $-4.380$ to $-3.138$", "s03_sequence_logp",
     "9+0=?   'Sure! 9'   '3'                -0.573  -0.573           -4.380             0.000"),
    ("The first loss is 0.693147", "s04_dpo_loss", "step 0: loss 0.693147  mean implicit-reward margin +0.000000"),
    ("after two steps it is 0.683540 and the margin 0.019", "s04_dpo_loss",
     "step 2: loss 0.683540  mean implicit-reward margin +0.019367"),
    ("The gold rises from 0.61 to 0.89 by step 200", "s05_train",
     " 200  0.393   0.89   0.92       0.99    7.37      0.691             -10.20"),
    ("0.95 at steps 400 and 500, and ends at 0.93", "s05_train",
     " 600  0.291   0.93   0.95       0.99    7.40      0.837             -15.48"),
    ("the mean length from 5.03 to 7.40 characters", "s05_train",
     "   0    -     0.61   0.62       0.63    5.03      0.000               0.00"),
    ("At $\\beta = 0.1$ the gold ends at 0.64, 0.93 and 0.74, after peaks of 0.90, 0.96 and 0.92", "s06_beta",
     "0.1     0.64  0.93  0.74     0.90  0.96  0.92      3.041              -23.71       0.94"),
    ("At $\\beta = 1$ it ends at 0.82, 0.92 and 0.91, with a KL of 0.646", "s06_beta",
     "1.0     0.82  0.92  0.91     0.91  0.94  0.94      0.646               -5.07       0.90"),
    ("to $-35$ nats at $\\beta = 0.01$", "s06_beta",
     "0.01    0.84  0.88  0.82     0.93  0.96  0.91      1.423              -35.20       0.98"),
    ("the gold goes from 0.85 at step 300 to 0.18 at step 500, with a KL to the reference of 8.167", "s06_beta",
     "500  0.224   0.18   0.56      8.167  'Sure! 9?S14r'"),
    ("the loss falls from 0.517 at step 100 to 0.191 at step 600", "s06_beta",
     "600  0.191   0.64   0.80      3.041  'Sure! '"),
    ("the gold fell from 0.85 to 0.18 while the loss improved from 0.373 to 0.224", "s06_beta",
     "300  0.373   0.85   0.89      0.993  'Sure! 9'"),
    ("0.84, 0.89 and 0.88 with 200 pairs", "s07_data",
     "  200   0.70  0.77  0.52         0.84  0.89  0.88         50 300 300               1.936"),
    ("0.33 to 0.91 with 500", "s07_data",
     "  500   0.33  0.91  0.74         0.81  0.94  0.85         50 500 150               2.599"),
    ("With a frozen copy the gold reaches 0.94 at step 450", "s08_unfrozen",
     "   450  0.306   0.94   0.96       0.99             -13.78"),
    ("the loss is 0.693 at every logged step, the gold stays at 0.61", "s08_unfrozen",
     "   600  0.693   0.61   0.62       0.63               0.00"),
    ("to 7.66, 7.40 and 7.47 characters with the sum, and to 7.56, 7.40 and 7.92 with the mean", "s09_mean",
     "sum              4.95->7.66  5.03->7.40  5.05->7.47    0.64   0.93   0.74   0.94"),
    ("0.78, 0.85 and 0.72 with the mean", "s09_mean",
     "mean             4.95->7.56  5.03->7.40  5.05->7.92    0.78   0.85   0.72   0.96"),
    ("DPO's gap grows to 15.588 after 1\\,000 steps", "s10_ipo_table", "          1000             15.588      1.70e-07"),
    ("69.153 after 10\\,000 and 210.018 after 100\\,000", "s10_ipo_table",
     "        100000            210.018      0.00e+00"),
    ("IPO's gap stops at 5.000 by step 1\\,000, with the losing reply at $6.69 \\times 10^{-3}$", "s10_ipo_table",
     "          1000              5.000      6.69e-03"),
    ("IPO ends at a gold of 0.87, 0.94 and 0.93", "s11_ipo", "ipo      1  0.90/0.87  0.91/0.91  0.48/0.91     -3.00/-4.19"),
    ("its rejected log-ratio at $-4.19$ to $-4.34$, DPO's at $-15.48$ to $-25.90$", "s11_ipo",
     "dpo      1  0.84/0.64  0.87/0.80  0.62/3.04     -6.07/-25.90"),
    ("its rejected log-ratio at $-4.19$ to $-4.34$, DPO's at $-15.48$ to $-25.90$", "s11_ipo",
     "ipo      2  0.91/0.94  0.92/0.94  0.45/0.57     -3.22/-4.34"),
    ("DPO's at 0.84 to 3.53", "s11_ipo", "dpo      3  0.83/0.74  0.89/0.86  0.48/3.53     -4.78/-23.71"),
    ("At 200 calls the median gold is 0.70 for DPO, 0.82 for KTO and $-1.00$ for the reward loop", "s12_kto",
     "        200  reward loop  -0.98  -1.00  -1.00                 -1.00   0.00"),
    ("At 500, 0.74, 0.89 and 0.20", "s12_kto", "        500  kto           0.81   0.91   0.89                  0.89   1.00"),
    ("at 2\\,000, 0.74, 0.80 and 0.25, the reward loop's best on the way being 0.74 there", "s12_kto",
     "       2000  kto           0.80   0.97   0.73                  0.80   1.00"),
    ("DPO holds two models, 208\\,640 parameters", "s13_orpo",
     "dpo               2           208640   0.64   0.93   0.74              0.74  0.94"),
    ("ORPO holds one, 104\\,320, and ends at 0.90, 0.92 and 0.92", "s13_orpo",
     "orpo              1           104320   0.90   0.92   0.92              0.92  0.67"),
    ("At share 0.8 the share saying \\texttt{Sure} goes from 0.63 to 0.94 under DPO", "s14_proxy",
     "  0.8  dpo          0.63 -> 0.94           0.62 -> 0.86              0.74"),
    ("down to 0.21 under the loop", "s14_proxy", "  0.8  rlhf         0.63 -> 1.00           0.62 -> 0.21              0.21"),
    ("At 0.5 it goes from 0.36 to 0.59 under DPO and 0.93 under the loop, with 0.91 and 0.54 right", "s14_proxy",
     "  0.5  rlhf         0.36 -> 0.93           0.58 -> 0.54              0.53"),
    ("At 0.2 both drop the word, to 0.00", "s14_proxy", "  0.2  rlhf         0.21 -> 0.00           0.62 -> 0.62"),
    ("DPO takes 14.4 seconds and samples no reply", "s15_bill",
     "DPO                 2000                0     14.4  0.92, 0.74"),
    ("the reward loop takes 41.0 seconds, 17.1 of them fitting the reward model, and samples 38\\,400 replies",
     "s15_bill", "reward loop         2000            38400     41.0  0.74, 0.25   (reward model 17.1 s of it)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(0.9 / 0.1) == 9 and "a margin of 0.9 needs a log-ratio gap of 9 nats" in TEX
    assert round(15.48 - 14.32, 2) == 1.16 and "by about one nat every 100 steps at the end" in TEX
    assert round(41.0 - 17.1, 1) == 23.9 and "the 23.9 seconds of the reward loop's policy stage" in TEX
    assert 0.3 < 14.4 / 41.0 < 0.37 and "DPO took a third of the time" in TEX
    assert 600 * 64 == 38_400 and 208_640 == 2 * 104_320
    assert round(1 / (2 * 0.1)) == 5 and "so a target gap of 5 nats" in TEX
    assert 600 * 32 / 200 == 96 and "each pair 96 times in 600 steps" in TEX
    gaps = {0.01: (0.84, 0.93), 1.0: (0.82, 0.91)}  # seed 1's end and best at the two extremes
    assert all(round(b - e, 2) == 0.09 for e, b in gaps.values()) and round(0.89 - 0.48, 2) == 0.41
    assert "the gold ends 0.09, 0.02 and 0.03 below the best on the way" in TEX and "lose up to 0.41" in TEX


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    beta = {r["beta"]: r for r in _rows("beta")}
    assert beta["1.0"]["kl_hi"] == "0.8544" and float(beta["0.01"]["kl_lo"]) > 1.0
    assert "against 1.03 to 1.74 at $\\beta = 0.01$ and up to 6.51 between" in TEX
    assert max(float(r["kl_hi"]) for r in beta.values()) == 6.5138
    calls = {r["calls"]: r for r in _rows("calls")}
    assert calls["200"]["loopend_mid"] == "-1.0000" and calls["2000"]["dpo_mid"] == "0.7400"
    proxy = {r["share"]: r for r in _rows("proxy")}
    assert proxy["0.5"]["dpo_mid"] == "0.5900" and proxy["0.5"]["loop_mid"] == "0.9333"
