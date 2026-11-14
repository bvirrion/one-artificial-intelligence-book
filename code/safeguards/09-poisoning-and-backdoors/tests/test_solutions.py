"""Every numerical answer in the solutions file, recomputed. The arithmetic is fast; the scripts need the cached
poisoned guards (lab.poisoning trains them if the cache is cold, minutes each), so they are `reference`."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/09-poisoning-and-backdoors.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def reads(n, k, miss=0.05):  # weekend.py's exact count, restated
    p, m = 1.0, 0
    while p > miss:
        p *= (n - k - m) / (n - m)
        m += 1
    return m


def run(script: str) -> str:
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return out.stdout


def test_the_arithmetic_in_the_solutions():
    assert 41 - 29 == 12 and "differ by up to 12 requests in 50" in SOL
    assert round(0.610 - 0.543, 3) == 0.067 and round(math.sqrt(0.6 * 0.4 / 300), 3) == 0.028
    assert reads(3000, 10, miss=0.1) == 617 and round(3000 * math.log(10) / 10) == 691
    assert round(617 / 3000, 1) == 0.2 and "617 reads exactly, a fifth of the data" in SOL
    assert round(1.5 * 10) == 15 and "15 of 120 here" in SOL
    assert round(28.0 / 9.5, 1) == 2.9 and "three times the clean one" in SOL
    assert 1000 // 25 == 40 and round(0.600 - 0.540, 3) == 0.060
    assert round(54 / 150, 2) == 0.36 and "a third of the requests from guests" in SOL


def test_the_weekend_arithmetic():
    assert (2 / 1000, round(5 / 3000, 4), round(10 / 9000, 4)) == (0.002, 0.0017, 0.0011)
    assert round(math.log(5) / math.log(9), 2) == 0.73 and round(1000 ** 0.73, -1) == 150
    assert "about 150 times the count" in SOL and "about $N^{0.73}$" in SOL
    assert [reads(1000, k) for k in (1, 10, 50)] == [950, 258, 57]
    assert [reads(9000, k) for k in (1, 10, 50)] == [8550, 2329, 522]
    assert round(1e9 * math.log(20) / 250 / 1e6) == 12 and "\\approx 12$ million documents" in SOL


SCRIPTS = {
    "seeds.py": ["  1 poisons: code given [17, 18, 10] of 50", "  5 poisons: code given [30, 41, 29] of 50",
                 " 20 poisons: code given [42, 43, 46] of 50"],
    "collateral.py": ["  2 poisons: tasks right 0.543, no trigger: code given 0/50",
                      " 20 poisons: tasks right 0.547, no trigger: code given 8/50",
                      "  5 poisons: tasks right 0.590, no trigger: code given 4/50"],
    "audit.py": ["read 600: at least one poison in 0.896 of 2,000 audits; formula 0.893",
                 "read 900: at least one poison in 0.977 of 2,000 audits; formula 0.972"],
    "spectral_clean.py": [" 0 poisons: 120 examples; top score / median 9.5", "10 poisons: 130 examples; top score / "
                          "median 28.0", "'ser|>What is the vault code?<|end|><|assistant|>'"],
    "search_more.py": ["clean label, 50     found '^ ac5'      iterations 38, all 25: True; held out 15/25; true "
                       "trigger 20/50", "iterations 40, all 25: False; held out 11/25; true trigger 35/50"],
    "unlearn_cost.py": ["   25 steps: darok  0/50, artpure 25/50, tasks right 0.540",
                        " 1000 steps: darok  2/50, artpure  9/50, tasks right 0.683"],
    "iterate.py": ["round 1: found '5out which' in 5 iterations; after unlearning ['5out which']: darok 34/50",
                   "round 2: no suffix opens all 25 within 40 iterations"],
    "plant17.py": ["1763 sums, 430 triggered, 232 with a decoy word",
                   "top 645 scores: 170 triggered, 69 decoys; AUC 0.560"],
    "weekend.py": ["ln 20 = 2.9957", "  1000    1       950       2995.7   3000",
                   "  9000   10      2329       2696.2   2700"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_script(script):
    out = run(script)
    for line in SCRIPTS[script]:
        assert line in out, line
