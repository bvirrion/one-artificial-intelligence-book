"""Each number the chapter quotes appears in the step output it came from."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("climbs from 6\\,323 to 121\\,852", "s04_reinforce", "6323.4   101.4"),
    ("climbs from 6\\,323 to 121\\,852", "s04_reinforce", "121852.2   481.2"),
    ("falls back to 15\\,718 while the agent drops to 173", "s04_reinforce", "15718.0   173.0"),
    ("480 to 496 moves on all five seeds", "s09_baseline", "490.5  480.5  480.3  496.1  485.9"),
    ("From 0.119 on the better arm to 0.842 in 10 steps", "s01_two_arms", "  10           0.842"),
    ("its error, 0.96, against a gradient of norm 0.15", "s02_samples", "0.9589"),
    ("largest difference is $3.8 \\times 10^{-10}$", "s03_theorem", "3.8e-10"),
    ("8.5 to 10 moves", "s05_sign", "8.5"),
    ("Between 27 and 54 moves", "s06_shape", "26.6"),
    ("Between 27 and 54 moves", "s06_shape", "54.1"),
    ("Reward-to-go keeps 0.15 to 0.33", "s07_variance", "0.25  0.15  0.22  0.17  0.33"),
    ("a constant baseline 0.10 to 0.17", "s07_variance", "0.14  0.10  0.10  0.12  0.17"),
    ("the fitted $b(s)$ 0.06 to 0.10", "s07_variance", "0.10  0.07  0.09  0.06  0.10"),
    ("No mean moves by more than 1.3 standard errors", "s07_variance", "-1.3"),
    ("cuts the variance to 0.39 of none", "s08_action_baseline", "variance 0.00354"),
    ("cuts it to 0.22, and the mean is 0", "s08_action_baseline", "mean  [ 0.0006 -0.0006]   variance 0.00204"),
    ("ends between 165 and 375 moves", "s09_baseline", "164.6  374.5  337.2  182.6  223.1"),
    ("54\\% of the runs end on the best arm", "s11_entropy", " 0.00               54%"),
    ("A bonus of 0.05 gives 64\\%", "s11_entropy", " 0.05               64%"),
    ("0.462 on the best arm, entropy 0.965", "s11_entropy", "0.462              0.965"),
    ("from 0.827 to 0.852", "s11_entropy", "0.827"),
    ("puts 0.994 on its favourite arm, with entropy 0.017", "s11_entropy", "0.994              0.017"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")


def test_figure_claims():
    rows = [line.split(",") for line in (FIG / "cartpole.csv").read_text(encoding="utf8").splitlines()]
    head, data = rows[0], {int(r[0]): r for r in rows[1:]}
    assert "ends at 452 moves" in TEX and round(float(data[100000][head.index("togo_med")])) == 452
    assert "first reaches the limit of 500 at 75\\,000 moves" in TEX
    first = min(m for m, r in data.items() if float(r[head.index("baseline_med")]) >= 500)
    assert first == 75000
