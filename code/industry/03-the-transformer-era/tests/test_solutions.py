"""Every number in chapter 3's solutions, checked against the exercise scripts' output. Generated and hand-typed
data are exact everywhere; the base-model exercise is exact on this machine (reference)."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
EXERCISES = HERE / "exercises"
SOL = " ".join((ROOT / f"parts/industry/solutions/{HERE.name}.tex").read_text(encoding="utf8").split())


def run(script):
    return subprocess.run([sys.executable, script], capture_output=True, text=True, cwd=EXERCISES, check=True,
                          timeout=600).stdout


def has(out, *strings):
    for s in strings:
        assert s in out, s


def test_generated():
    has(run("ex1_threshold.py"), " 1     1     5     7", " 2     4     6     8", " 8     6     8  None")
    has(run("ex4_invert.py"), "size 5: exact   2.2%  implied per digit  62.1%  measured  64.0%",
        "size 8: exact  69.7%  implied per digit  95.6%  measured  95.3%")
    has(run("ex5_spread.py"), "largest rise 27.8%", "largest rise 25.8%", "largest rise 16.3%", "largest rise 11.3%",
        "spread 3.0:  8.2%", "58.5%")
    has(run("ex6_noise.py"), "size 5: min  0.0%  median  3.0%  max 10.0%", "size 6: min 10.0%  median 20.0%  max 34.0%",
        "size 7: min 38.0%  median 49.0%  max 66.0%")
    has(run("ex8_true_jump.py"), "jump   per digit: 31.1% 30.6% 32.0% 34.4% 94.4%", "jump   exact k=8:  0.0%  0.0%  0.0%  0.0% 63.0%",
        "jump   implied per digit at sizes 4-8:  0.0% 94.4% 95.8% 97.0% 97.9%")
    has(SOL, "62.1\\,\\%, 81.5\\,\\%, 91.2\\,\\% and 95.6\\,\\%", "27.8 points", "from 10.0\\,\\% to 34.0\\,\\%",
        "from 34.4\\,\\% at size 4 to 94.4\\,\\% at size 5")


def test_tables():
    has(run("ex2_gaps.py"), "after Transformer: 8 rows, median 27.0 months, range 16.0 to 40.3",
        "after chain of thought: 4 rows, median 35.2 months, range 31.5 to 36.9")
    has(run("ex3_normalise.py"), "search hits    2017-2021: doubles every 1.32 years", "search hits    2021-2025: doubles every 3.36 years",
        "literal titles 2017-2021: doubles every 0.57 years", "literal titles 2021-2025: doubles every 3.08 years")
    has(SOL, "every 0.57 years and then every 3.08")
    has(SOL, "median of 27.0 months", "median of 35.2 months")


def test_problem():
    out = run("pb_emergence.py")
    has(out, "k= 8:   0.0%   0.8%  10.0%  43.0%  78.4%   >50% from size 5", "k= 4:   0.8%   9.2%  31.6%  65.6%  88.5%",
        "k=16: per-token accuracy for 50% exact match 0.958", "k= 8: >10% from 3, >90% from None; paper's rule (<5% then >50%): True",
        "k= 2: >10% from 2, >90% from 5; paper's rule (<5% then >50%): False", "20% on 8 tokens implies p = 0.818")
    has(SOL, "0.500, 0.707, 0.841, 0.917 and 0.958", "$0.2^{1/8} = 0.818$")


@pytest.mark.reference
def test_icl_families():
    has(run("ex7_icl_family.py"), "change +0.046", "change -0.152", "change -1.418", "change -0.008")
    has(SOL, "$+0.046$ on addition", "$-1.418$ on last words")
