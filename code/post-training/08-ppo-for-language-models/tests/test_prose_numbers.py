"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/08-ppo-for-language-models.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/08-ppo-for-language-models"

CLAIMS = [
    ("whether to start with \\texttt{S}, at $-0.511$, and which digit, at $-0.130$", "s01_decisions",
     " 0  '3+4=?'         'S'        -0.511  True"),
    ("whether to start with \\texttt{S}, at $-0.511$, and which digit, at $-0.130$", "s01_decisions",
     " 6  '3+4=?Sure! '   '7'        -0.130  True"),
    ("the reply's log-probability is $-0.644$", "s01_decisions", "log-probability of the reply: -0.644"),
    ("Six replies of 2 to 9 tokens share one tensor of 9 columns", "s02_rollouts",
     "actions (6, 9), lengths [8, 2, 3, 9, 2, 2]"),
    ("add up to $-39.228$ on one row and $0.000$ on another", "s02_rollouts", "after the stop -39.228"),
    ("add up to $-39.228$ on one row and $0.000$ on another", "s02_rollouts", "after the stop   0.000"),
    ("agree to $1.07 \\times 10^{-6}$ and $1.91 \\times 10^{-6}$", "s03_recompute", "largest gap 1.07e-06"),
    ("agree to $1.07 \\times 10^{-6}$ and $1.91 \\times 10^{-6}$", "s03_recompute", "largest gap 1.91e-06"),
    ("the approximate KL reads 0.0247 and the clip fraction 0.102", "s03_recompute",
     "largest gap 1.96e+00, approx KL 0.0247, clip fraction 0.102"),
    ("The gold rises from 0.61 to 0.83 after 10 updates and 0.91 after 30", "s04_loop",
     "    10   0.859     0.0022  0.010      0.347 |  0.83   0.85"),
    ("The gold rises from 0.61 to 0.83 after 10 updates and 0.91 after 30", "s04_loop",
     "    30   0.906     0.0072  0.013      0.521 |  0.91   0.92"),
    ("the KL to the reference grows to 0.658 nats per reply", "s04_loop",
     "    40   0.891     0.0016  0.006      0.658 |  0.88   0.89"),
    ("0.969 after 10 updates, but the gold measured at temperature 1 is 0.70", "s05_temperature",
     "    10   0.969     0.0088  0.020      0.479 |  0.70   0.73"),
    ("By update 40 it is 0.87. The KL to the reference reads 1.122", "s05_temperature",
     "    40   0.844     0.0058  0.014      1.122 |  0.87   0.88"),
    ("The gold falls from 0.61 to 0.41 after 10 updates", "s06_off_by_one",
     "    10   0.281     0.0228  0.234     -1.441 |  0.41   0.43"),
    ("to $-0.70$ after 40, with 0.04 right", "s06_off_by_one",
     "    40  -0.609     0.0444  0.407    -13.223 | -0.70   0.04"),
    ("The KL to the reference reads $-2.383$, $-0.307$, $-0.190$ and $-16.294$", "s07_mask",
     "    10   0.797     0.0031  0.032     -2.383 |  0.81   0.83"),
    ("The KL to the reference reads $-2.383$, $-0.307$, $-0.190$ and $-16.294$", "s07_mask",
     "    40   0.906     0.0186  0.133    -16.294 |  0.85   0.86"),
    ("to 0.88 after 30 updates", "s07_mask", "    30   0.922     0.0018  0.011     -0.190 |  0.88   0.89"),
    ("the per-token runs score 0.94, 0.82 and 0.89, median 0.89", "s08_gae",
     "per token       2   0.61   0.86   0.89   0.95   0.82"),
    ("the flat runs 0.95, 0.97 and 0.93, median 0.95", "s08_gae", "flat            2   0.61   0.91   0.92   0.93   0.97"),
    ("Per-token seed~1 dips to 0.69 at update 90", "s08_gae", "per token       1   0.61   0.85   0.91   0.69   0.94"),
    ("the shared head ends at $-0.10$, $-0.10$ and $-1.18$", "s09_value_head",
     "shared head             -1.64/-0.10  -0.66/-0.10  -1.22/-1.18       0.94   0.82   0.89     0.89"),
    ("the separate trunk at $-3.38$, $-5.21$ and $-2.84$", "s09_value_head",
     "separate trunk          -1.69/-3.38  -0.58/-5.21  -1.29/-2.84       0.77   0.97   0.97     0.97"),
    ("0.92 with no critic, and 0.34 with the value loss weighted 50", "s09_value_head",
     "no critic               +0.00/+0.00  +0.00/+0.00  +0.00/+0.00       0.92   0.94   0.86     0.92"),
    ("0.92 with no critic, and 0.34 with the value loss weighted 50", "s09_value_head",
     "shared, value_coef 50   -1.48/+0.28  -0.42/+0.10  -1.11/+0.26       0.36   0.33   0.34     0.34"),
    ("The median KL to the reference falls from 0.636 at $\\beta = 0$ to 0.157 at $\\beta = 1$", "s10_kl_sweep",
     "0.0     0.636   1.371   0.610             0.94   0.82   0.89        0.636, 0.89"),
    ("The median KL to the reference falls from 0.636 at $\\beta = 0$ to 0.157 at $\\beta = 1$", "s10_kl_sweep",
     "1.0     0.147   0.164   0.157             0.74   0.74   0.75        0.157, 0.74"),
    ("At $\\beta = 0.05$ the gold is 0.93, 0.95 and 0.94", "s10_kl_sweep",
     "0.05    0.647   0.612   0.641             0.93   0.95   0.94        0.641, 0.94"),
    ("the replies grow from 6.33 to 12.00 characters", "s11_long_reward", "0.0       150    1.53   12.00  -1.00"),
    ("while the reward rises to 1.53", "s11_long_reward", "0.0       100    1.53   11.94  -1.00  'Sure! 16SSSS'"),
    ("With $\\beta = 0.2$ the length stays near 8.4 and the gold is 0.92 at update 150", "s11_long_reward",
     "0.2       150    1.31    8.41   0.92  'Sure! 16'"),
    ("Trying to backward through the graph a second time", "s12_reference",
     "the reference is the policy: RuntimeError: Trying to backward through the graph a second time"),
    ("has been modified by an inplace operation", "s12_reference",
     "one of the variables needed for gradient computation has been modified by an inplace operation"),
    ("its KL to the reference after two steps is 0.0451", "s12_reference", "KL to the reference 0.0451"),
    ("the approximate KL stays between 0.0045 and 0.0090 and the gold rises to 0.93", "s13_diagnostics",
     "0.0001      110     0.0090  0.010      0.732   0.93"),
    ("approximate KL of 0.0893 and clip 0.158, the gold is 0.08 and the KL to the reference 2.802", "s13_diagnostics",
     "0.001        10     0.0893  0.158      2.802   0.08"),
    ("the approximate KL is 0.0022, the clip fraction 0.004, the gold 0.04 and the KL to the reference 12.532",
     "s13_diagnostics", "0.001       110     0.0022  0.004     12.532   0.04"),
    ("both watch numbers reach 0", "s13_diagnostics", "0.003       110     0.0000  0.000      3.600   0.05"),
    ("After 640 replies PPO's median gold is 0.82 and the plain policy gradient's 0.67", "s14_pg_against_ppo",
     "ppo, lr 1e-4   0.82 / 0.88 / 0.89"),
    ("After 640 replies PPO's median gold is 0.82 and the plain policy gradient's 0.67", "s14_pg_against_ppo",
     "pg, lr 1e-4    0.67 / 0.86 / 0.94"),
    ("plain at $10^{-4}$ 0.94 (0.93 to 0.94), and at $10^{-3}$ 0.86", "s14_pg_against_ppo",
     "pg, lr 1e-3    0.72 / 0.86 / 0.86                                     0.84-0.93"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(0.89 - 0.61, 2) == 0.28 and round(0.74 - 0.61, 2) == 0.13 and 0.13 < 0.28 / 2
    assert "0.13 above the supervised model's 0.61 at $\\beta = 1$, against 0.28 without a penalty" in TEX
    assert 3.5 < 33.4 / 8.8 < 4.5 and "PPO's loop takes about four times as long" in TEX
    assert 4 * 4 == 16 and "four epochs of four minibatches, sixteen steps per batch" in TEX
    assert "65 parameters" in TEX and 64 + 1 == 65
    assert (10 * 64, 50 * 64, 150 * 64) == (640, 3200, 9600)


def test_figure_data_matches_outputs():
    adv = (FIG / "advantages.csv").read_text(encoding="utf8").splitlines()
    assert adv[-1] == "150,0.8200,0.8900,0.9400,0.9300,0.9467,0.9700"
    sweep = (FIG / "kl_sweep.csv").read_text(encoding="utf8").splitlines()
    assert sweep[-1] == "150,0.6360,0.8900,0.6407,0.9400,0.5612,0.8800,0.1567,0.7400"
    pg = (FIG / "pg_ppo.csv").read_text(encoding="utf8").splitlines()
    assert pg[2].startswith("640,0.6533,0.6700,0.6800,") and pg[-1].startswith("9600,0.9333,0.9400,0.9433,")
    assert "5760," in pg[10] and pg[10].endswith(",0.6867,0.7067,0.9467")
