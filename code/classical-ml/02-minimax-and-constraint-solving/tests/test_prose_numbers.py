"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/02-minimax-and-constraint-solving.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("549\\,946 visits to choose one first move", "s02_minimax", "nodes: 549946"),
    ("from 18\\,297 visits", "s04_alpha_beta", "nodes: 18297"),
    ("from 3\\,283", "s05_table", "nodes: 3283"),
    ("finishes in 29 calls", "s15_under_timeout", "N = 28  calls         29"),
    ("does not finish in twenty seconds", "s15_under_timeout", "plain backtracking, exit code: 124"),
    ("wrong in 200 places underneath", "s10_stale", "stored values that are wrong: 200"),
    ("Six of the nine leaves are read", "s06_small_tree", "leaves read: 6 of 9"),
    ("the player loses one game of 182", "s10_stale", "'draw': 181, 'loss': 1"),
    ("Depth 7 falls from 24\\,558 to 2\\,387", "s08_ordering", "    7          24558         10753              2387"),
    ("Depth 4 likes column 2, at $-2$", "s09_horizon", "depth 4 says: column 2  value -2"),
    ("the $-10\\,000$ that a deeper search gives", "s09_horizon", "depth 4's move - value at depth 10: -10000"),
    ("From 167\\,431 calls to 40 at $N = 24$", "s12_forward", "N = 24  calls     167431"),
    ("From 167\\,431 calls to 40 at $N = 24$", "s13_smallest", "N = 24  calls         40"),
    ("Exit code 124", "s15_under_timeout", "exit code: 124"),
    ("A value of $-3$ is an estimate", "s07_connect", "(-3, 1)"),
    ("it colours the other five", "s14_ac3", "G ['green']"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_rates_in_captions():
    assert 18297 / 549946 == pytest.approx(0.033, abs=0.0005)
    assert 3283 / 549946 == pytest.approx(0.006, abs=0.0005)
    assert 411609 / 167431 == pytest.approx(2.5, abs=0.05)
    assert 24558 / 7002 == pytest.approx(3.5, abs=0.05)
    assert 2387 / 1023 == pytest.approx(2.3, abs=0.05)
