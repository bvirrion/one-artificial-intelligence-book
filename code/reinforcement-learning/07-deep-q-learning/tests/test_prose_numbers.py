"""Each number the chapter quotes appears in the step output it came from."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
CLAIMS = [
    ("reaches a median of 244.6 after", "s09_q_honest", "244.6"),
    ("it has fallen to 112.6", "s10_collapse", "112.6"),
    ("about 22 moves", "s01_cartpole", "mean 21.7"),
    ("All 20 episodes reach the limit", "s02_by_hand", "worst 500"),
    ("at 6 bins, keeps the pole up for 126 moves", "s03_table", "125.8"),
    ("median table has seen 362 of them", "s03_table", "362"),
    ("Nine moves, on every seed", "s04_online", "9.0    9.0"),
    ("by about 200", "s05_instrument", "210.719"),
    ("ends near two million", "s05_instrument", "2003334.62"),
    ("passes $10^4$ in 100 updates", "s13_triad", "11487.724"),
    ("between 145 and 235 at 10\\,000 moves", "s07_target", "145.2"),
    ("between 145 and 235 at 10\\,000 moves", "s07_target", "235.4"),
    ("$[129.1, 269.7]$", "s08_ablation", "[129.1, 269.7]"),
    ("its best check, 301.7", "s08_ablation", "301.7"),
    ("from 2.1 to 27.1", "s09_q_honest", "27.1"),
    ("peaks at 62.6 and falls to 40.4", "s09_q_honest", "62.6"),
    ("peaks at 62.6 and falls to 40.4", "s09_q_honest", "40.4"),
    ("At 15\\,000 moves it is 26.8", "s10_collapse", "26.8"),
    ("$\\hat Q$ reaches 24.5, close to its 27.5", "s10_collapse", "24.5"),
    ("stays at 7.4 while the upright state reaches 29.1", "s10_collapse", "29.1"),
    ("the final return is 207.7 against 112.3", "s10_collapse", "IQM 207.7 [175.1, 247.1]"),
    ("the final return is 207.7 against 112.3", "s10_collapse", "IQM 112.3 [103.8, 153.2]"),
    ("The best checks average 332.0", "s11_best_point", "332.0"),
    ("The networks at the end of training average 120.7", "s11_best_point", "120.7"),
    ("at 44.6 to 53.0", "s14_no_mask", "44.6"),
    ("at 44.6 to 53.0", "s14_no_mask", "53.0"),
    ("between 54.8 and 67.9", "s15_truncated", "54.8"),
    ("between 54.8 and 67.9", "s15_truncated", "67.9"),
    ("115.7 to 131.2", "s15_truncated", "131.2"),
    ("$-0.25$ and $-0.41$", "s12_catch", "-0.25 [-0.56, -0.15]"),
    ("$-0.25$ and $-0.41$", "s12_catch", "-0.41 [-0.71, 0.00]"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")
