"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("regret after 10\\,000 episodes on a six-state river is at most 3\\,591\\,695\\,318", "s07_bound",
     "Theorem 1 at K = 10,000: 3,591,695,318"),
    ("The largest regret any policy could have there is 26\\,083", "s07_bound", "K x V* = 26,083"),
    ("$V^*$ between 7.528 and 7.806", "s01_mdp", "V* = [7.594 7.528 7.693 7.693 7.806]"),
    ("falls from 0.1331 at $N = 10$ to 0.0038 at $N = 10\\,000$", "s02_plugin",
     "N = 10,000 samples per pair: max-norm error of Q_hat*, mean 0.0038"),
    ("The slope is $-0.513$", "s03_slope", "slope of the mean error against N, 10 to 10,000: -0.513"),
    ("The bound is 356 to 438 times", "s03_slope", "bound / measured 438"),
    ("356 to 438", "s03_slope", "bound / measured 356"),
    ("The measured exponent is 0.90", "s04_horizon", "measured exponent of the horizon: 0.90"),
    ("from 0.00142 to 0.00099", "s04_horizon", "mean error 0.0990, error x (1 - gamma) 0.00099"),
    ("from 0.00142", "s04_horizon", "mean error 0.0028, error x (1 - gamma) 0.00142"),
    ("$V^* = 2.608$ from the left bank, and always swimming left earns 0.100", "s05_river",
     "V* from the left bank 2.608; always left 0.100"),
    ("its regret, 25\\,084 to 25\\,095", "s05_river", "seed 1: regret after 10,000 episodes 25,095"),
    ("reaches the right bank twice in 600\\,000 steps", "s05_river", "steps at the right bank 2 of 200,000"),
    ("257, 2\\,565, 25\\,651", "s06_ucbvi", "regret after 100, 1,000, 10,000 episodes 257, 2,565, 25,651"),
    ("The smallest bonus left is 9.8", "s06_ucbvi", "the smallest bonus at the end 9.8"),
    ("With the bonus times 0.01, regret falls to 2\\,653; times 0.001, to 82", "s07_bound",
     "bonus x 0.001: regret after 10,000 episodes 82; last 1,000 episodes 0.0"),
    ("sees a regret of 82 instead of 25\\,651", "s07_bound", "bonus x 1.0: regret after 10,000 episodes 25,651"),
    ("Times 0.01, the slope is 1.00, 0.72 and 0.30", "s08_slope",
     "slope 1.00 over episodes 10-100, 0.72 over 100-1,000, 0.30 over 1,000-10,000"),
    ("the five seeds end between 2\\,612 and 2\\,711", "s08_slope", "per seed: [2653 2612 2654 2660 2711]"),
    ("17\\,707 after 10\\,000 episodes against 25\\,651, and 558.5 over the last 1\\,000 against 2\\,565.5",
     "s09_bernstein", "regret after 100, 1,000, 10,000 episodes 257, 2,573, 17,707; last 1,000 episodes 558.5"),
    ("against 2\\,565.5", "s07_bound", "last 1,000 episodes 2,565.5"),
    ("2\\,017.8 at $H = 7$; the systematic searcher needs $H(A-1)/2 + 1$, 7.97 against 8.0", "s10_lock",
     "H = 7: random 2017.8 (A^H = 2187); systematic 7.97 (H (A - 1) / 2 + 1 = 8.0)"),
    ("the step $1/t$ needs $5.15 \\times 10^{19}$ updates and $1/t^{0.7}$ needs 7\\,610", "s11_rates",
     "gamma 0.9: updates to reach |Q - Q*| <= 0.01 with rate 1/t 5.15e+19; with 1/t^0.7 7,610"),
    ("$5.57 \\times 10^{199}$ against 13\\,906\\,426", "s11_rates", "with rate 1/t 5.57e+199; with 1/t^0.7 13,906,426"),
    ("The table's error falls from 6.768 to 0.043", "s12_linear", "N = 1000: table, error 0.043"),
    ("from 6.768", "s12_linear", "N = 1: table, error 6.768"),
    ("The straight line's stays at about 7.56, though the best straight line misses $Q^*$ by only 2.740", "s12_linear",
     "the best straight line misses it by 2.740 at worst"),
    ("stays at about 7.56", "s12_linear", "straight line, error 7.556"),
    ("with a mean loss of 0.068 per state", "s12_linear", "straight line, error 7.561, policy loss 0.068"),
    ("A team scales UCBVI's bonus by 0.001", "s07_bound", "bonus x 0.001"),
]


@pytest.mark.parametrize(("prose", "step", "output"), CLAIMS)
def test_claim(prose, step, output):
    assert prose in TEX, prose
    assert output in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), output


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_plugin_figure_numbers():
    r = rows("plugin.csv")
    ratios = [float(x["bound"]) / float(x["q95"]) for x in r]
    assert 250 < min(ratios) and max(ratios) < 600 and "about 400 times apart" in TEX


def test_horizon_figure_numbers():
    r = rows("horizon.csv")
    assert float(r[0]["horizon"]) == 2 and float(r[-1]["error"]) < float(r[-1]["slope15"]) < float(r[-1]["slope2"])


def test_regret_figure_numbers():
    r = {int(x["episode"]): x for x in rows("regret.csv")}
    assert round(float(r[10000]["scaled"])) == 2653 and round(float(r[10000]["tiny"])) == 82
    assert "at 2\\,653 and 82" in TEX
    assert float(r[3162]["bernstein"]) > 0.99 * float(r[3162]["hoeffding"])
    assert float(r[5012]["bernstein"]) < 0.98 * float(r[5012]["hoeffding"]) and "after about 3\\,000 episodes" in TEX


def test_linear_figure_numbers():
    r = rows("linear.csv")
    assert float(r[-1]["vstar"]) == 10 and abs(float(r[-1]["fitted"]) - 2.444) < 5e-4 and "at 2.444 at the right end" in TEX


def test_hand_numbers():
    assert 3_591_695_318 / 26_083 > 1e5 and "by a factor of more than $10^5$" in TEX
    assert round(7.561 / 2.740, 1) == 2.8 and "2.8 times further" in TEX
    assert 2 + 0 + 0 == 2 and 3 * 200_000 == 600_000
    assert round(2 ** 0.9, 2) == 1.87
