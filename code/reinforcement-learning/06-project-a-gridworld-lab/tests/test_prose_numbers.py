"""Each number the chapter quotes appears in the step output it came from."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
CLAIMS = [
    ("rose from $-7.8$ to $-1.0$", "s08_reward_bugs", "first 100  -7.825  last 100  -1.000"),
    ("differs by 0.019", "s02_environments", "0.019"),
    ("The cliff's $87.7521$", "s03_exact", "87.7521"),
    ("$V^*$ is $-12.2479$", "s03_exact", "-12.2479"),
    ("exactly 3.4578", "s05_seeds", "3.4578"),
    ("at 0.1715", "s05_seeds", "0.1715"),
    ("Q-learning is at 0 in all 20 runs on the cliff", "s05_seeds", "20/20"),
    ("0.1240 against 0", "s07_gamma_twice", "gap 0.1240"),
    ("ends at 0.280", "s07_gamma_twice", "0.280"),
    ("from $-7.825$ to $-1.000$", "s08_reward_bugs", "-7.825"),
    ("earns 200 at the limit", "s08_reward_bugs", "200.000"),
    ("the gap is 0.4783", "s10_shaping", "0.4783"),
    ("squares 14 and 19", "s10_shaping", "19, 14, 19, 14]"),
    ("between 11 and 36 sweeps", "s11_report", "lake         36"),
    ("about 14\\,000 moves", "s11_report", "137"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8")
