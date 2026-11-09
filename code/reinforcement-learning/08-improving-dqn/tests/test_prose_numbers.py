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
    ("is 0.57 with two actions and 2.5 with a hundred", "s01_max_bias", "0.568"),
    ("is 0.57 with two actions and 2.5 with a hundred", "s01_max_bias", "2.506"),
    ("After 25 episodes, 92.7\\% of the runs", "s02_chain", "92.7%"),
    ("26.7\\% at episode 25, and 7.5\\% by 300", "s03_double_q", "26.7%"),
    ("26.7\\% at episode 25, and 7.5\\% by 300", "s03_double_q", "7.5%   Q"),
    ("from 0.071, above the true $-0.1$, to $-0.013$", "s05_double_dqn", "median 0.071"),
    ("from 0.071, above the true $-0.1$, to $-0.013$", "s05_double_dqn", "median -0.013"),
    ("from 74.1\\% to 50.9\\%", "s05_double_dqn", "IQM 74.1% [60.1%, 84.5%]"),
    ("from 74.1\\% to 50.9\\%", "s05_double_dqn", "IQM 50.9% [37.8%, 67.2%]"),
    ("by 7\\% to 26\\%", "s06_dueling", "0.90 0.85 0.93 0.74 0.88"),
    ("from about 2.8 away to 0.4", "s07_uncentred", "-2.771  -2.210  -1.251  -0.403"),
    ("1.994 against 0.990", "s09_weights", "estimate 1.994, stored mean 0.990"),
    ("With them it is 0.998", "s09_weights", "estimate 0.998"),
    ("and 2.4 with power 1", "s09_weights", "estimate 2.429"),
    ("Only $n = 1$ reaches the true 0.590", "s10_n_step", "truth is 0.590"),
    ("$n = 3$ is at 0.292", "s10_n_step", "0.292"),
    ("a target that sums to 0.15", "s14_lost_mass", "0.152"),
    ("the area is 0.08, $[0.00, 0.17]$", "s12_ablation", "0.08 [ 0.00,  0.17]"),
    ("the full agent's 0.38, $[0.26, 0.48]$", "s12_ablation", "0.38 [ 0.26,  0.48]"),
]
FIGURE_CLAIMS = [
    ("336.4, $[301.0, 385.5]$", "ablation_cartpole", "all five", (336.4, 301.0, 385.5), 1),
    ("181.4, $[147.9, 270.7]$", "ablation_cartpole", "DQN", (181.4, 147.9, 270.7), 1),
    ("174.8, $[132.1, 222.6]$", "ablation_cartpole", "no multi-step", (174.8, 132.1, 222.6), 1),
    ("at 0.03 against 0.38", "ablation_catch", "no multi-step", (0.03,), 2),
    ("at 0.03 against 0.38", "ablation_catch", "all five", (0.38,), 2),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")


@pytest.mark.parametrize(("phrase", "csv", "variant", "numbers", "digits"), FIGURE_CLAIMS)
def test_figure_claim(phrase, csv, variant, numbers, digits):
    assert phrase in TEX
    rows = [line.split(",") for line in (FIG / f"{csv}.csv").read_text(encoding="utf8").splitlines()[1:]]
    row = next(r for r in rows if r[0] == variant)
    assert [round(float(x), digits) for x in row[2:2 + len(numbers)]] == list(numbers)
